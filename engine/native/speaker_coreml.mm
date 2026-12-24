// Native CPU-only CoreML bridge for WeSpeaker ResNet34-LM (256-d speaker embeddings)
// using Kaldi-style 80-bin Mel filterbanks with per-bin CMN (matching Voice.swift).
//
// Compile:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared \
//     -framework Foundation -framework CoreML -framework Accelerate \
//     engine/native/speaker_coreml.mm -o .model-cache/wespeaker/libspeaker_coreml.dylib

#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" {

void* speaker_coreml_create(const char* mlmodelc_path, char* err_buf, size_t err_len);
void speaker_coreml_destroy(void* handle);
int speaker_coreml_fbank(
    void* handle,
    const float* pcm,
    int32_t n_samples,
    float* out_feats,
    int32_t max_frames,
    int32_t* out_frames);
int speaker_coreml_embed_fbank(
    void* handle,
    const float* feats,
    int32_t n_frames,
    float* out_emb256);
int speaker_coreml_embed_pcm(
    void* handle,
    const float* pcm,
    int32_t n_samples,
    float* out_emb256);

}  // extern "C"

namespace {

constexpr int32_t kSampleRate = 16000;
constexpr int32_t kWin = 400;
constexpr int32_t kHop = 160;
constexpr int32_t kNfft = 512;
constexpr int32_t kHalfFft = kNfft / 2;       // 256
constexpr int32_t kFreqBins = kHalfFft + 1;   // 257
constexpr int32_t kMelBins = 80;
constexpr int32_t kMinFrames = 25;
constexpr int32_t kMaxFrames = 3000;
constexpr int32_t kEmbDim = 256;
constexpr float kLogFloor = 1.1920929e-07f;

inline void set_err(char* buf, size_t len, const char* msg) {
  if (!buf || len == 0) return;
  std::snprintf(buf, len, "%s", msg ? msg : "unknown error");
}

inline double hz_to_mel(double hz) {
  return 1127.0 * std::log(1.0 + hz / 700.0);
}

inline float fp16_bits_to_float(uint16_t h) {
  __fp16 val;
  std::memcpy(&val, &h, sizeof(h));
  return static_cast<float>(val);
}

struct SpeakerHandle {
  std::mutex mu;
  MLModel* model = nil;
  FFTSetup fft = nullptr;
  std::vector<float> window;   // [kWin]
  std::vector<float> filters;  // [kMelBins * kFreqBins]

  ~SpeakerHandle() {
    if (fft) {
      vDSP_destroy_fftsetup(fft);
      fft = nullptr;
    }
    model = nil;
  }

  void init_frontend() {
    fft = vDSP_create_fftsetup(9, kFFTRadix2);
    window.resize(kWin);
    for (int i = 0; i < kWin; ++i) {
      window[i] = static_cast<float>(
          0.54 - 0.46 * std::cos(2.0 * M_PI * static_cast<double>(i) / static_cast<double>(kWin - 1)));
    }
    const double lo = hz_to_mel(20.0);
    const double step = (hz_to_mel(8000.0) - lo) / static_cast<double>(kMelBins + 1);
    filters.assign(kMelBins * kFreqBins, 0.0f);
    for (int b = 0; b < kMelBins; ++b) {
      const double l = lo + static_cast<double>(b) * step;
      const double c = l + step;
      const double r = c + step;
      for (int k = 0; k < kHalfFft; ++k) {
        const double m = hz_to_mel(static_cast<double>(k) * static_cast<double>(kSampleRate) / static_cast<double>(kNfft));
        if (m > l && m < r) {
          filters[b * kFreqBins + k] = static_cast<float>(m <= c ? (m - l) / step : (r - m) / step);
        }
      }
    }
  }

  int compute_fbank(const float* pcm, int32_t n_samples, float* out_feats, int32_t max_frames, int32_t* out_frames) {
    if (!pcm || n_samples < kWin) {
      if (out_frames) *out_frames = 0;
      return 1;
    }
    int32_t t_count = 1 + (n_samples - kWin) / kHop;
    if (t_count < kMinFrames) {
      if (out_frames) *out_frames = 0;
      return 1;
    }
    if (t_count > kMaxFrames) t_count = kMaxFrames;
    if (out_frames) *out_frames = t_count;
    if (!out_feats) return 0;
    if (max_frames < t_count) return -2;

    std::vector<float> power(static_cast<size_t>(kFreqBins) * static_cast<size_t>(t_count), 0.0f);
    std::vector<float> re(kHalfFft, 0.0f);
    std::vector<float> im(kHalfFft, 0.0f);
    std::vector<float> frame_win(kWin, 0.0f);
    std::vector<float> padded(kNfft, 0.0f);

    for (int32_t t = 0; t < t_count; ++t) {
      const float* src = pcm + static_cast<size_t>(t) * kHop;
      double sum = 0.0;
      for (int i = 0; i < kWin; ++i) {
        if (!std::isfinite(src[i])) return -3;
        const float v = src[i] * 32768.0f;
        frame_win[i] = v;
        sum += static_cast<double>(v);
      }
      const float mean = static_cast<float>(sum / static_cast<double>(kWin));
      for (int i = 0; i < kWin; ++i) {
        frame_win[i] -= mean;
      }
      for (int i = kWin - 1; i > 0; --i) {
        frame_win[i] -= 0.97f * frame_win[i - 1];
      }
      frame_win[0] -= 0.97f * frame_win[0];
      for (int i = 0; i < kWin; ++i) {
        padded[i] = frame_win[i] * window[i];
      }
      std::fill(padded.begin() + kWin, padded.end(), 0.0f);

      DSPSplitComplex z;
      z.realp = re.data();
      z.imagp = im.data();
      vDSP_ctoz(reinterpret_cast<const DSPComplex*>(padded.data()), 2, &z, 1, kHalfFft);
      vDSP_fft_zrip(fft, &z, 1, 9, FFT_FORWARD);

      // vDSP real FFT output is scaled by 2; DC is packed in r[0], Nyquist in m[0] (unused since filters[*,256]=0).
      power[static_cast<size_t>(t)] = (re[0] * re[0]) * 0.25f;
      for (int k = 1; k < kHalfFft; ++k) {
        power[static_cast<size_t>(k) * t_count + t] = (re[k] * re[k] + im[k] * im[k]) * 0.25f;
      }
    }

    std::vector<float> fb(static_cast<size_t>(kMelBins) * static_cast<size_t>(t_count), 0.0f);
    vDSP_mmul(
        filters.data(), 1,
        power.data(), 1,
        fb.data(), 1,
        static_cast<vDSP_Length>(kMelBins),
        static_cast<vDSP_Length>(t_count),
        static_cast<vDSP_Length>(kFreqBins));

    for (int b = 0; b < kMelBins; ++b) {
      float* row = fb.data() + static_cast<size_t>(b) * t_count;
      double sum = 0.0;
      for (int32_t t = 0; t < t_count; ++t) {
        const float lv = std::log(std::max(row[t], kLogFloor));
        if (!std::isfinite(lv)) return -3;
        row[t] = lv;
        sum += static_cast<double>(lv);
      }
      const float mean = static_cast<float>(sum / static_cast<double>(t_count));
      if (!std::isfinite(mean)) return -3;
      for (int32_t t = 0; t < t_count; ++t) {
        const float centered = row[t] - mean;
        if (!std::isfinite(centered)) return -3;
        out_feats[static_cast<size_t>(t) * kMelBins + b] = centered;
      }
    }
    return 0;
  }

  int run_embed(const float* feats, int32_t n_frames, float* out_emb256) {
    if (!feats || !out_emb256) return -1;
    if (n_frames < kMinFrames) return 1;
    if (n_frames > kMaxFrames) n_frames = kMaxFrames;

    @autoreleasepool {
      NSError* err = nil;
      NSArray<NSNumber*>* shape = @[@1, @(n_frames), @(kMelBins)];
      MLMultiArray* input = [[MLMultiArray alloc] initWithShape:shape
                                                       dataType:MLMultiArrayDataTypeFloat32
                                                          error:&err];
      if (!input || err) return -2;

      if (input.strides.count < 3) return -2;
      const NSInteger s0 = input.strides[0].integerValue;
      const NSInteger s1 = input.strides[1].integerValue;
      const NSInteger s2 = input.strides[2].integerValue;
      float* dst = static_cast<float*>(input.dataPointer);
      if (s2 == 1 && s1 == kMelBins && s0 >= n_frames * kMelBins) {
        std::memcpy(dst, feats, static_cast<size_t>(n_frames) * kMelBins * sizeof(float));
      } else {
        for (int32_t t = 0; t < n_frames; ++t) {
          for (int b = 0; b < kMelBins; ++b) {
            dst[t * s1 + b * s2] = feats[static_cast<size_t>(t) * kMelBins + b];
          }
        }
      }

      MLDictionaryFeatureProvider* provider =
          [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"feats": input} error:&err];
      if (!provider || err) return -3;

      id<MLFeatureProvider> out = [model predictionFromFeatures:provider error:&err];
      if (!out || err) return -4;

      MLMultiArray* emb = [out featureValueForName:@"embs"].multiArrayValue;
      if (!emb || emb.count != kEmbDim) return -5;

      const NSArray<NSNumber*>* eshape = emb.shape;
      const NSArray<NSNumber*>* estrides = emb.strides;
      const NSInteger rank = eshape.count;
      if (rank <= 0 || estrides.count != rank) return -5;

      const MLMultiArrayDataType dt = emb.dataType;
      const void* raw_ptr = emb.dataPointer;
      if (!raw_ptr) return -5;
      std::vector<float> vec(kEmbDim, 0.0f);
      double norm_sq = 0.0;

      for (int32_t idx = 0; idx < kEmbDim; ++idx) {
        float val = 0.0f;
        NSInteger rem = idx;
        NSInteger offset = 0;
        for (NSInteger d = rank - 1; d >= 0; --d) {
          const NSInteger dim = eshape[d].integerValue;
          const NSInteger coord = dim > 0 ? (rem % dim) : 0;
          rem = dim > 0 ? (rem / dim) : 0;
          offset += coord * estrides[d].integerValue;
        }
        if (dt == MLMultiArrayDataTypeFloat32) {
          val = static_cast<const float*>(raw_ptr)[offset];
        } else if (dt == MLMultiArrayDataTypeFloat16) {
          val = fp16_bits_to_float(static_cast<const uint16_t*>(raw_ptr)[offset]);
        } else if (dt == MLMultiArrayDataTypeDouble) {
          val = static_cast<float>(static_cast<const double*>(raw_ptr)[offset]);
        } else {
          val = emb[idx].floatValue;
        }
        if (!std::isfinite(val)) return -6;
        vec[idx] = val;
        norm_sq += static_cast<double>(val) * static_cast<double>(val);
      }

      if (!(norm_sq > 0.0) || !std::isfinite(norm_sq)) return -7;
      const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
      for (int32_t i = 0; i < kEmbDim; ++i) {
        out_emb256[i] = vec[i] * inv_norm;
      }
      return 0;
    }
  }
};

}  // namespace

extern "C" {

void* speaker_coreml_create(const char* mlmodelc_path, char* err_buf, size_t err_len) {
  if (!mlmodelc_path || mlmodelc_path[0] == '\0') {
    set_err(err_buf, err_len, "empty mlmodelc_path");
    return nullptr;
  }
  @autoreleasepool {
    NSError* err = nil;
    NSString* ns_path = [NSString stringWithUTF8String:mlmodelc_path];
    if (!ns_path) {
      set_err(err_buf, err_len, "invalid UTF-8 mlmodelc_path");
      return nullptr;
    }
    NSURL* url = [NSURL fileURLWithPath:ns_path isDirectory:YES];
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUOnly;

    MLModel* model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!model || err) {
      std::string msg = "failed to load speaker.mlmodelc: ";
      msg += (err ? err.localizedDescription.UTF8String : "unknown");
      set_err(err_buf, err_len, msg.c_str());
      return nullptr;
    }

    auto* handle = new SpeakerHandle();
    handle->model = model;
    handle->init_frontend();

    // Warm up once at [1, 50, 80] and verify output contract.
    std::vector<float> zero_feats(50 * kMelBins, 0.0f);
    std::vector<float> warm_emb(kEmbDim, 0.0f);
    int rc = handle->run_embed(zero_feats.data(), 50, warm_emb.data());
    if (rc != 0) {
      char msg[128];
      std::snprintf(msg, sizeof(msg), "speaker warmup failed with rc=%d", rc);
      set_err(err_buf, err_len, msg);
      delete handle;
      return nullptr;
    }
    return handle;
  }
}

void speaker_coreml_destroy(void* handle) {
  if (!handle) return;
  delete static_cast<SpeakerHandle*>(handle);
}

int speaker_coreml_fbank(
    void* handle,
    const float* pcm,
    int32_t n_samples,
    float* out_feats,
    int32_t max_frames,
    int32_t* out_frames) {
  if (!handle) return -1;
  auto* h = static_cast<SpeakerHandle*>(handle);
  std::lock_guard<std::mutex> lock(h->mu);
  return h->compute_fbank(pcm, n_samples, out_feats, max_frames, out_frames);
}

int speaker_coreml_embed_fbank(
    void* handle,
    const float* feats,
    int32_t n_frames,
    float* out_emb256) {
  if (!handle) return -1;
  auto* h = static_cast<SpeakerHandle*>(handle);
  std::lock_guard<std::mutex> lock(h->mu);
  return h->run_embed(feats, n_frames, out_emb256);
}

int speaker_coreml_embed_pcm(
    void* handle,
    const float* pcm,
    int32_t n_samples,
    float* out_emb256) {
  if (!handle || !out_emb256) return -1;
  auto* h = static_cast<SpeakerHandle*>(handle);
  std::lock_guard<std::mutex> lock(h->mu);
  int32_t n_frames = 0;
  int rc = h->compute_fbank(pcm, n_samples, nullptr, 0, &n_frames);
  if (rc != 0) return rc;
  std::vector<float> feats(static_cast<size_t>(n_frames) * kMelBins, 0.0f);
  rc = h->compute_fbank(pcm, n_samples, feats.data(), n_frames, &n_frames);
  if (rc != 0) return rc;
  return h->run_embed(feats.data(), n_frames, out_emb256);
}

}  // extern "C"

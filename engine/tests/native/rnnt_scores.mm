#include "../../native/nemo_ane.mm"
#include <random>

// Standalone decoder checks. They use the same CPU implementation as the
// CoreML service and require neither a model download nor an ANE device.
int main() {
  std::mt19937 generator(4327);
  std::uniform_real_distribution<float> sample(-25.0f, 25.0f);
  for (int count : {1, 4, 7, 80, 3001}) {
    std::vector<float> logits(count);
    std::vector<double> scratch(count);
    for (int shape = 0; shape < 4; ++shape) {
      for (auto& x : logits) x = shape == 0 ? -8.0f : sample(generator);
      if (shape == 2) logits.back() = 1000.0f;
      if (shape == 3) logits.front() = -1000.0f;
      const long double top = *std::max_element(logits.begin(), logits.end());
      long double sum = 0.0L;
      for (float x : logits) sum += std::exp((long double)x - top);
      const double expected = (double)(top + std::log(sum));
      const double actual = RnntDecoder::logsumexp(logits.data(), count, scratch.data());
      if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-12) return 1;
    }
  }

  RnntDecoder decoder;
  decoder.hidden = 1;
  decoder.layers = 1;
  decoder.outputs = 3;
  decoder.blank = 2;
  decoder.beam = 2;
  decoder.embed = {-0.5f, 0.5f, 0.0f};
  auto matrix = [](int rows, std::vector<float> weights) {
    Q8Mat m;
    m.rows = rows;
    m.cols = 1;
    m.is_q8 = false;
    m.f32 = std::move(weights);
    return m;
  };
  decoder.lstm_ih = {matrix(4, {0.1f, 0.3f, 0.5f, 0.7f})};
  decoder.lstm_hh = {matrix(4, {0.2f, 0.4f, 0.6f, 0.8f})};
  decoder.lstm_b = {{0.1f, 0.0f, 0.0f, 0.0f}};
  decoder.joint_pred_w = matrix(1, {1.0f});
  decoder.joint_pred_b = {0.0f};
  decoder.joint_out_w = matrix(3, {-1.0f, 1.0f, 0.5f});
  decoder.joint_out_b = {0.5f, 0.0f, 1.0f};
  RnntDecoder::PredScratch scratch{{0.0f}, std::vector<float>(4), {0.0f}};
  auto initial = std::make_shared<RnntDecoder::PredCacheEntry>();
  decoder.pred_step(decoder.blank, nullptr, *initial, scratch);
  decoder.initial_prediction = initial;

  for (bool merge_first : {false, true}) {
    for (float ratio : {0.25f, 1.0f, 2.0f}) {
      decoder.max_ratio = ratio;
      for (int frames : {1, 3, 9}) {
        std::vector<float> enc(frames);
        for (auto& x : enc) x = sample(generator);
        std::vector<NemoAneToken> diagnostic, production;
        std::vector<RnntDecoder::NBestItem> nbest;
        double score;
        if (decoder.decode_beam_ex(enc.data(), frames, nullptr, nullptr, diagnostic, merge_first, &nbest) ||
            decoder.decode_beam_ex(enc.data(), frames, nullptr, nullptr, production, merge_first, nullptr, &score)) return 2;
        if (nbest.empty() || score != nbest.front().norm_score || diagnostic.size() != production.size()) return 3;
        for (size_t i = 0; i < diagnostic.size(); ++i) {
          if (diagnostic[i].token_id != production[i].token_id || diagnostic[i].frame != production[i].frame) return 4;
        }
      }
    }
  }
  return 0;
}

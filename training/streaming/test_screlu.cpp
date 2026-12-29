// Test private kernels from the engine's unity build before any cp rounding.
#include "../../src/evaluation.cpp"
#include <cassert>
#include <iostream>

int main(int argc, char **argv)
{
    using namespace fast_engine;
    assert(argc > 3);
    NeuralHalfkpQuantModel model;
    model.screlu = true;
    model.b2 = -987654321;
    std::array<std::array<std::int32_t, NEURAL_SIMPLE_MAX_HIDDEN>, 2> hidden{};
    for (int width : {1, 7, 8, 13, 511, 512})
    {
        model.hidden_size = width;
        model.w2.resize(2 * width);
        for (int qa : {1, 255, 6736, 32768})
        {
            model.activation_scale = qa;
            for (int offset = -1; offset <= qa + 1; offset += 2 * width)
            {
                std::int64_t expected = model.b2;
                for (int i = 0; i < 2 * width; ++i)
                {
                    const int value = offset + i;
                    hidden[i / width][i % width] = value;
                    model.w2[i] = i % 3 == 0 ? -32768 : 32767;
                    const std::int64_t a = std::clamp(value, 0, qa);
                    expected += a * a * model.w2[i];
                }
                assert(halfkp_quant_output_from_hidden(model, hidden) == expected);
            }
        }
    }
    for (auto &side : hidden)
        side.fill(std::numeric_limits<std::int32_t>::max());
    std::fill(model.w2.begin(), model.w2.end(), -32768);
    assert(halfkp_quant_output_from_hidden(model, hidden) == model.b2 - (std::int64_t{1} << 55));
    model.output_weight_scale = 32768;
    for (int sign : {-1, 1})
    {
        assert(halfkp_quant_output_to_cp(model, sign * (std::int64_t{1} << 62)) == sign * 30000);
        assert(halfkp_quant_output_to_cp(model, sign * (std::int64_t{1} << 44)) == sign * 600);
    }
    model.activation_scale = 10;
    model.output_weight_scale = 24;
    assert(halfkp_quant_output_to_cp(model, -1) == -1);
    assert(halfkp_quant_output_to_cp(model, 1) == 1);

    std::string error;
    EngineConfig cfg;
    cfg.eval_backend = EvalBackend::NeuralHalfkpQuantAccum;
    chess::Board board;
    NeuralAccumulator accum;
    for (int file : {1, 2, 1})
    {
        assert(load_neural_halfkp_quant_model(argv[file], error));
        assert(!neural_accumulator_matches(board, cfg, accum));
        refresh_neural_accumulator_for_config(board, cfg, accum);
        assert(neural_accumulator_matches(board, cfg, accum));
        const int score = evaluate_white_pov_with_accumulator(board, cfg, &accum);
        assert(score == (file == 1 ? 600 : 300));
        NeuralAccumulator null_child;
        copy_neural_accumulator_for_config(accum, cfg, null_child);
        board.makeNullMove();
        null_child.board_hash = board.hash();
        assert(neural_accumulator_matches(board, cfg, null_child));
        clear_eval_cache();
        assert(evaluate_white_pov_with_accumulator(board, cfg, &null_child) == score);
        board.unmakeNullMove();
    }
    for (int file = 3; file < argc; ++file)
    {
        assert(!load_neural_halfkp_quant_model(argv[file], error));
        assert(!error.empty());
        assert(neural_accumulator_matches(board, cfg, accum));
    }
#if SHAKEYBOT_HAS_AVX2_KERNELS
    std::cout << "AVX2 active: " << neural_cpu_supports_avx2() << '\n';
#endif
}

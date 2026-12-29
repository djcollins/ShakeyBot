// Exercise private kernels before rounding and both eager and lazy accumulator updates.
#include "../../src/evaluation.cpp"
#include <cassert>
#include <iostream>

using namespace fast_engine;

static void test_dot()
{
    NeuralHalfkpQuantModel model;
    model.material_heads = true;
    model.b2_layer = {-987654321, 991, 1, 7654321};
    std::array<std::array<std::int32_t, NEURAL_SIMPLE_MAX_HIDDEN>, 2> hidden{};
    for (const int width : {1, 7, 8, 13, 511, 512})
    {
        model.hidden_size = width;
        model.w2.resize(8 * width);
        for (const int qa : {1, 255, 6736, 32768})
        {
            model.activation_scale = qa;
            for (int h = 0; h < 4; ++h)
            {
                std::int64_t expected = model.b2_layer[h];
                for (int i = 0; i < 2 * width; ++i)
                {
                    const int value = i % 3 == 0 ? -1 : i % 3 == 1 ? qa + 1 : i;
                    hidden[i / width][i % width] = value;
                    const std::int16_t w = (i+h) % 3 == 0 ? -32768 : 32767;
                    model.w2[2 * h * width + i] = w;
                    expected += std::int64_t{std::clamp(value, 0, qa)} * w;
                }
                assert(halfkp_quant_output_from_hidden(model, hidden, h) == expected);
            }
        }
    }
    model.activation_scale = 100;
    model.output_weight_scale = 24;
    model.output_scale_cp = 1200;
    for (int sign : {-1, 1})
    {
        assert(halfkp_quant_output_to_cp(model, sign) == sign);
        assert(halfkp_quant_output_to_cp(model, sign * (std::int64_t{1} << 62)) == sign * 30000);
    }
}

static void check_board(const chess::Board &board, const EngineConfig &cfg, const NeuralAccumulator &acc,
                        int count, int expected)
{
    assert(board.occ().count() == count);
    assert(halfkp_material_head(board) == (count <= 8 ? 0 : count <= 16 ? 1 : count <= 24 ? 2 : 3));
    assert(neural_accumulator_matches(board, cfg, acc));
    // Direct calls avoid KPK adjudication, fallback and the evaluation cache.
    assert(evaluate_neural_halfkp_white_pov(board) == expected);
    assert(evaluate_neural_halfkp_quant_white_pov(board) == expected);
    assert(evaluate_neural_halfkp_quant_accumulator_white_pov(board, acc) == expected);
}

int main(int argc, char **argv)
{
    assert(argc > 4);
    test_dot();
    EngineConfig cfg;
    cfg.eval_backend = EvalBackend::NeuralHalfkpQuantAccum;
    std::string error;
    assert(load_neural_halfkp_model(argv[1], error));
    chess::Board board;
    NeuralAccumulator parent;
    for (int model : {2, 3, 2})
    {
        assert(load_neural_halfkp_quant_model(argv[model], error));
        assert(!neural_accumulator_matches(board, cfg, parent));
        refresh_neural_accumulator_for_config(board, cfg, parent);
        assert(neural_accumulator_matches(board, cfg, parent));
        const auto score = evaluate_white_pov_with_accumulator(board, cfg, &parent);
        assert((score == 600) == (model == 3));
    }
    for (int file = 4; file < argc; ++file)
    {
        assert(!load_neural_halfkp_quant_model(argv[file], error));
        assert(!error.empty() && neural_accumulator_matches(board, cfg, parent));
    }
    std::string fen, uci;
    int before, after, score, next_score, checked = 0;
    while (std::cin >> before >> after >> score >> next_score >> uci)
    {
        std::getline(std::cin >> std::ws, fen);
        assert(board.setFen(fen));
        refresh_neural_accumulator_for_config(board, cfg, parent);
        check_board(board, cfg, parent, before, score);
        NeuralAccumulator eager, lazy, fresh;
        if (uci == "null")
        {
            copy_neural_accumulator_for_config(parent, cfg, eager);
            board.makeNullMove();
        }
        else
        {
            const auto move = chess::uci::uciToMove(board, uci);
            chess::Movelist moves;
            chess::movegen::legalmoves(moves, board);
            assert(std::find(moves.begin(), moves.end(), move) != moves.end());
            const auto moving = board.at(move.from());
            const auto captured = board.at(move.typeOf() == chess::Move::ENPASSANT ? move.to().ep_square() : move.to());
            const auto rook = board.at(move.to());
            assert(update_neural_accumulator_for_move(parent, board, move, cfg, eager));
            board.makeMove(move);
            assert(materialize_neural_halfkp_quant_accumulator_for_move(
                parent, board, move, moving, captured, rook, lazy));
            check_board(board, cfg, lazy, after, next_score);
            assert(lazy.storage.halfkp_quant_pre_activation == eager.storage.halfkp_quant_pre_activation);
        }
        eager.board_hash = board.hash();
        check_board(board, cfg, eager, after, next_score);
        refresh_neural_accumulator_for_config(board, cfg, fresh);
        assert(fresh.storage.halfkp_quant_pre_activation == eager.storage.halfkp_quant_pre_activation);
        ++checked;
    }
    assert(checked >= 38);
#if SHAKEYBOT_HAS_AVX2_KERNELS
    std::cout << "AVX2 active: " << neural_cpu_supports_avx2() << '\n';
#endif
#if SHAKEYBOT_HAS_AVX512_KERNELS
    std::cout << "AVX512 active: " << neural_cpu_supports_avx512() << '\n';
#endif
}

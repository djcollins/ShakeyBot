// Check a float HalfKP export at both public engine boundaries.
#include "fast_engine/evaluation.hpp"
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    using namespace fast_engine;
    std::string error,fen;
    if (argc!=2 || !load_neural_halfkp_model(argv[1],error)) {
        std::cerr<<error<<"\n";
        return 1;
    }
    EngineConfig cfg;
    cfg.eval_backend=EvalBackend::NeuralHalfkp;
    cfg.neural_endgame_fallback=false;
    while(std::getline(std::cin,fen)) {
        chess::Board board;
        if(!board.setFen(fen)) return 2;
        auto white=evaluate_white_pov_with_config(board,cfg);
        auto stm=evaluate_for_side_to_move_with_config(board,cfg);
        auto tempo=tempo_bonus_for_side_to_move(board,cfg);
        if(stm!=tempo+(board.sideToMove()==chess::Color::WHITE?white:-white)) return 3;
        std::cout<<white<<" "<<stm<<" "<<tempo<<"\n";
    }
}

// Build this translation unit as a shared library. Each call owns one raw
// chunk. Caller owns the output memory and supplies space for all variants.
#include "chess.hpp"
#include <cstdio>
#include <cstring>

struct StreamRow {
    std::uint16_t indices[60];
    std::uint8_t mask[60];
    std::int8_t stm;
    std::uint8_t reserved[3];
    float target;
};
static_assert(sizeof(StreamRow)==188 && offsetof(StreamRow,target)==184);

// Counts: source, skipped, train, held out, clipped sources, white to move,
// checkmates, stalemates, playable checks, no castling rights (retained),
// negative, zero, positive. Audit mode also emits the validation set.
extern "C" int stream_halfkp(const char* bytes, size_t size, const unsigned char* skip,
                             size_t rows, int mode, StreamRow* out, size_t capacity,
                             uint64_t* counts, char* error, size_t error_size) {
    size_t i=0, written=0;
    try {
        if (!rows || rows>10000 || capacity<4*rows || mode<0 || mode>2)
            throw std::runtime_error("Invalid chunk dimensions");
        const char* end=bytes+size;
        auto emit=[&](const std::string& fen, float target) {
            auto enc=encode_fen_halfkp(fen);
            auto& dst=out[written++];
            std::copy(enc.indices.begin(),enc.indices.end(),dst.indices);
            std::copy(enc.mask.begin(),enc.mask.end(),dst.mask);
            dst.stm=enc.stm;
            std::fill_n(dst.reserved,3,0);
            dst.target=target;
        };
        chess::Board board;
        for (;i<rows;i++) {
            const char* nl=static_cast<const char*>(std::memchr(bytes,'\n',end-bytes));
            if (!nl || nl-bytes>200) throw std::runtime_error("Invalid CSV row length");
            auto [fen,raw]=split_csv_row(std::string(bytes,nl));
            bytes=nl+1;
            ++counts[0];
            if (mode==0) {
                validate_training_example(fen,raw);
                if (std::abs(raw*100-std::round(raw*100))>1e-8 || !board.setFen(fen))
                    throw std::runtime_error("Invalid FEN or nonintegral centipawns");
                bool white=board.sideToMove()==chess::Color::WHITE;
                counts[5]+=white;
                counts[raw<0?10:raw==0?11:12]++;
                counts[4]+=std::abs(raw)>12;
                chess::Movelist moves;
                chess::movegen::legalmoves(moves,board);
                if (moves.empty()) {
                    const bool mate=board.inCheck();
                    counts[mate?6:7]++;
                    const long expected=mate ? (white ? -3000 : 3000) : 0;
                    if (std::lround(raw*100)!=expected)
                        throw std::runtime_error("Bad mate or stalemate score");
                } else if (board.inCheck()) ++counts[8];
            }
            if (skip[i]) {++counts[1]; continue;}
            bool val=is_validation_position(fen,50,true);
            bool horizontal=!has_castling_rights(fen);
            counts[9]+=horizontal;
            counts[val?3:2]+=horizontal?4:2;
            if (val!=(mode!=1)) continue;
            float target=normalize_label(raw,1200).first;
            emit(fen,target);
            emit(color_flip_fen_vertical(fen),-target);
            if (horizontal) {
                auto flipped=horizontal_flip_fen(fen);
                emit(flipped,target);
                emit(color_flip_fen_vertical(flipped),-target);
            }
        }
        if (bytes!=end) throw std::runtime_error("Excess CSV data");
        return static_cast<int>(written);
    } catch (const std::exception& e) {
        std::snprintf(error,error_size,"row %zu: %s",i+1,e.what());
        return -1;
    }
}

#include "system/global.h"
#include "system/manager.h"

std::string kDataFile = "data.db";
std::string kMetaFile = "meta.db";

Manager<Key, Value>* g_manager = nullptr;
BufferPool* g_bufferPool = nullptr;

double kLoadFactor = 1.0;

std::string indexTypeName(IndexType indexType) {
    switch (indexType) {
        case IndexType::POCO_TREE:
            return "PoCo-Tree";
        case IndexType::BTREE:
            return "BTree";
        case IndexType::BTREE_COMPRESSED:
            return "BTreeCompressed";
        case IndexType::POCO_TREE_COMPRESSED:
            return "PoCo-Tree-Compressed";
        case IndexType::PGM_INDEX:
            return "PGM-Index";
        case IndexType::FITING_TREE:
            return "FITing-Tree";
        case IndexType::ALEX:
            return "ALEX";
        case IndexType::LIPP:
            return "LIPP";
        default:
            return "Unknown Index Type";
    }
}

IndexType indexTypeFromString(const std::string& str) {
    if (str == "pocotree")
        return IndexType::POCO_TREE;
    else if (str == "btree" || str == "bplustree")
        return IndexType::BTREE;
    else if (str == "btreecompressed" || str == "bplustreecompressed")
        return IndexType::BTREE_COMPRESSED;
    else if (str == "pocotreecompressed")
        return IndexType::POCO_TREE_COMPRESSED;
    else if (str == "pgm" || str == "pgmindex")
        return IndexType::PGM_INDEX;
    else if (str == "fitingtree" || str == "fiting")
        return IndexType::FITING_TREE;
    else if (str == "alex")
        return IndexType::ALEX;
    else if (str == "lipp")
        return IndexType::LIPP;
    else
        throw std::invalid_argument("Invalid index type: " + str);
}

std::string keyDistributionName(KeyDistribution keyDist) {
    switch (keyDist) {
        case KeyDistribution::SEQUENTIAL:
            return "Sequential";
        case KeyDistribution::RANDOM:
            return "Random";
        case KeyDistribution::TIMESTAMP:
            return "Timestamp";
        default:
            return "Unknown Key Distribution";
    }
}

KeyDistribution keyDistributionFromString(const std::string& str) {
    if (str == "sequential")
        return KeyDistribution::SEQUENTIAL;
    else if (str == "random")
        return KeyDistribution::RANDOM;
    else if (str == "timestamp")
        return KeyDistribution::TIMESTAMP;
    else
        throw std::invalid_argument("Invalid key distribution: " + str);
}
#pragma once
#include "system/global.h"

class PageTable {
public:
    static constexpr size_t kInitialTableSize = 1024 * 1024;
    PageTable(): nextPageID(1) { map.reserve(kInitialTableSize); }
    ~PageTable() { }

    void unset(PageID key) {
        freePageIDs.push(key);
        map.erase(key); 
    }

    Offset set(PageID key, Offset value) {
        auto it = map.find(key);
        if (it != map.end()) {
            Offset oldValue = it->second;
            it->second = value;
            return oldValue;
        }
        map[key] = value;
        return 0;
    }

    Offset get(PageID key) const {
        auto it = map.find(key);
        if (it != map.end())
            return it->second;
        assert(false);
        return 0;
    }

    PageID getNextPageID() { 
        if (!freePageIDs.empty()) {
            PageID id = freePageIDs.front();
            freePageIDs.pop();
            return id;
        }
        return nextPageID++;
    }

private:
    PageID nextPageID;
    std::unordered_map<PageID, Offset> map;
    std::queue<PageID> freePageIDs;
};
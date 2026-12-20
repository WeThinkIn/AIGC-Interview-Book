class AllOne {
    struct Bucket {
        int count;
        unordered_set<string> keys;
    };
    list<Bucket> buckets;
    using It = list<Bucket>::iterator;
    unordered_map<string, It> at;

public:
    void inc(string key) {
        auto it = at.find(key);
        auto cur = it == at.end() ? buckets.end() : it->second;
        int count = cur == buckets.end() ? 1 : cur->count + 1;
        auto dest = cur == buckets.end() ? buckets.begin() : next(cur);
        if (dest == buckets.end() || dest->count != count)
            dest = buckets.insert(dest, Bucket{count, {}});
        dest->keys.insert(key);
        at[key] = dest;
        if (cur != buckets.end()) {
            cur->keys.erase(key);
            if (cur->keys.empty()) buckets.erase(cur);
        }
    }
    void dec(string key) {
        auto cur = at.at(key);
        if (cur->count == 1)
            at.erase(key);
        else {
            int count = cur->count - 1;
            auto dest = cur != buckets.begin() && prev(cur)->count == count
                            ? prev(cur)
                            : buckets.insert(cur, Bucket{count, {}});
            dest->keys.insert(key);
            at[key] = dest;
        }
        cur->keys.erase(key);
        if (cur->keys.empty()) buckets.erase(cur);
    }
    string getMaxKey() {
        return buckets.empty() ? "" : *buckets.back().keys.begin();
    }
    string getMinKey() {
        return buckets.empty() ? "" : *buckets.front().keys.begin();
    }
};

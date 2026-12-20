class LRUCache {
    using Entry = list<pair<int, int>>;
    Entry recent;
    unordered_map<int, Entry::iterator> at;
    int limit;

public:
    LRUCache(int capacity) : limit(capacity) { at.reserve(capacity); }
    int get(int key) {
        auto it = at.find(key);
        if (it == at.end()) return -1;
        recent.splice(recent.begin(), recent, it->second);
        return it->second->second;
    }
    void put(int key, int value) {
        auto it = at.find(key);
        if (it != at.end()) {
            it->second->second = value;
            recent.splice(recent.begin(), recent, it->second);
            return;
        }
        if (recent.size() == limit) {
            at.erase(recent.back().first);
            recent.pop_back();
        }
        recent.emplace_front(key, value);
        at[key] = recent.begin();
    }
};

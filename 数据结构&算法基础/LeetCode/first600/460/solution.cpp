class LFUCache {
    struct Item {
        int value, count;
        list<int>::iterator pos;
    };
    int cap, least = 0;
    unordered_map<int, Item> items;
    unordered_map<int, list<int>> groups;
    void touch(int key, Item& v) {
        auto& old = groups[v.count];
        old.erase(v.pos);
        if (old.empty()) {
            groups.erase(v.count);
            if (v.count == least) least++;
        }
        auto& q = groups[++v.count];
        q.push_front(key);
        v.pos = q.begin();
    }

public:
    LFUCache(int capacity) : cap(capacity) {}
    int get(int key) {
        auto it = items.find(key);
        if (it == items.end()) return -1;
        touch(key, it->second);
        return it->second.value;
    }
    void put(int key, int value) {
        if (!cap) return;
        auto it = items.find(key);
        if (it != items.end()) {
            it->second.value = value;
            touch(key, it->second);
            return;
        }
        if (items.size() == cap) {
            auto& q = groups[least];
            items.erase(q.back());
            q.pop_back();
            if (q.empty()) groups.erase(least);
        }
        least = 1;
        auto& q = groups[1];
        q.push_front(key);
        items.emplace(key, Item{value, 1, q.begin()});
    }
};

class LRUCache {
    struct Entry {
        int key = 0, value = 0, prev = 0, next = 0;
    };
    vector<Entry> nodes;
    unordered_map<int, int> index;
    void detach(int id) {
        int p = nodes[id].prev, q = nodes[id].next;
        nodes[p].next = q;
        nodes[q].prev = p;
    }
    void front(int id) {
        int old = nodes[0].next;
        nodes[id].prev = 0;
        nodes[id].next = old;
        nodes[old].prev = id;
        nodes[0].next = id;
    }

public:
    LRUCache(int capacity) : nodes(capacity + 1) {
        index.reserve(capacity);
    }
    int get(int key) {
        auto it = index.find(key);
        if (it == index.end()) return -1;
        int id = it->second;
        detach(id);
        front(id);
        return nodes[id].value;
    }
    void put(int key, int value) {
        auto it = index.find(key);
        int id;
        if (it != index.end()) {
            id = it->second;
            detach(id);
        } else {
            if (index.size() + 1 == nodes.size()) {
                id = nodes[0].prev;
                detach(id);
                index.erase(nodes[id].key);
            } else
                id = index.size() + 1;
            nodes[id].key = key;
            index[key] = id;
        }
        nodes[id].value = value;
        front(id);
    }
};

class LRUCache {
    struct Entry {
        int key = 0, value = 0, prev = 0, next = 0;
    };
    unsigned short slot[10001]{};
    vector<Entry> nodes;
    int count = 0;

    void unlinkNode(int i) {
        int a = nodes[i].prev, b = nodes[i].next;
        nodes[a].next = b;
        nodes[b].prev = a;
    }
    void placeFirst(int i) {
        int first = nodes[0].next;
        nodes[i].prev = 0;
        nodes[i].next = first;
        nodes[first].prev = i;
        nodes[0].next = i;
    }

public:
    LRUCache(int capacity) : nodes(capacity + 1) {}
    int get(int key) {
        int i = slot[key];
        if (!i) return -1;
        if (nodes[0].next != i) {
            unlinkNode(i);
            placeFirst(i);
        }
        return nodes[i].value;
    }
    void put(int key, int value) {
        int i = slot[key];
        if (i) {
            unlinkNode(i);
        } else {
            if (count + 1 == nodes.size()) {
                i = nodes[0].prev;
                slot[nodes[i].key] = 0;
                unlinkNode(i);
            } else {
                i = ++count;
            }
            nodes[i].key = key;
            slot[key] = i;
        }
        nodes[i].value = value;
        placeFirst(i);
    }
};

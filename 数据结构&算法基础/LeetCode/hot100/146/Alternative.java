class LRUCache {
    private final int[] keys, values, prev, next;
    private final Map<Integer, Integer> index;
    public LRUCache(int capacity) {
        keys = new int[capacity + 1];
        values = new int[capacity + 1];
        prev = new int[capacity + 1];
        next = new int[capacity + 1];
        index = new HashMap<>(capacity * 2);
    }
    private void detach(int id) {
        int p = prev[id], q = next[id];
        next[p] = q;
        prev[q] = p;
    }
    private void front(int id) {
        int old = next[0];
        prev[id] = 0;
        next[id] = old;
        prev[old] = id;
        next[0] = id;
    }
    public int get(int key) {
        Integer id = index.get(key);
        if (id == null) return -1;
        detach(id);
        front(id);
        return values[id];
    }
    public void put(int key, int value) {
        Integer id = index.get(key);
        if (id != null)
            detach(id);
        else {
            if (index.size() + 1 == keys.length) {
                id = prev[0];
                detach(id);
                index.remove(keys[id]);
            } else
                id = index.size() + 1;
            keys[id] = key;
            index.put(key, id);
        }
        values[id] = value;
        front(id);
    }
}

class LFUCache {
    private static class Entry {
        int val, count = 1;
        Entry(int val) {
            this.val = val;
        }
    }
    private final int cap;
    private int least;
    private final Map<Integer, Entry> items = new HashMap<>();
    private final Map<Integer, LinkedHashSet<Integer>> groups = new HashMap<>();
    public LFUCache(int capacity) {
        cap = capacity;
    }
    private void touch(int key, Entry v) {
        var old = groups.get(v.count);
        old.remove(key);
        if (old.isEmpty()) {
            groups.remove(v.count);
            if (v.count == least) least++;
        }
        groups.computeIfAbsent(++v.count, k -> new LinkedHashSet<>()).add(key);
    }
    public int get(int key) {
        Entry v = items.get(key);
        if (v == null) return -1;
        touch(key, v);
        return v.val;
    }
    public void put(int key, int value) {
        if (cap == 0) return;
        Entry v = items.get(key);
        if (v != null) {
            v.val = value;
            touch(key, v);
            return;
        }
        if (items.size() == cap) {
            var q = groups.get(least);
            int k = q.iterator().next();
            q.remove(k);
            items.remove(k);
            if (q.isEmpty()) groups.remove(least);
        }
        least = 1;
        items.put(key, new Entry(value));
        groups.computeIfAbsent(1, k -> new LinkedHashSet<>()).add(key);
    }
}

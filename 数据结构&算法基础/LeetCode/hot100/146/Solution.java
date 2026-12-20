class LRUCache {
    private final LinkedHashMap<Integer, Integer> map;
    private final int limit;
    public LRUCache(int capacity) {
        limit = capacity;
        map = new LinkedHashMap<>(capacity, 0.75f, true);
    }
    public int get(int key) {
        return map.getOrDefault(key, -1);
    }
    public void put(int key, int value) {
        map.put(key, value);
        if (map.size() > limit)
            map.remove(map.keySet().iterator().next());
    }
}

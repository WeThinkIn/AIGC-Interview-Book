class RandomizedSet {
    private final ArrayList<Integer> values = new ArrayList<>();
    private final Map<Integer, Integer> ids = new HashMap<>();
    public boolean insert(int val) {
        if (ids.putIfAbsent(val, values.size()) != null) return false;
        values.add(val);
        return true;
    }
    public boolean remove(int val) {
        Integer i = ids.remove(val);
        if (i == null) return false;
        int last = values.remove(values.size() - 1);
        if (i < values.size()) {
            values.set(i, last);
            ids.put(last, i);
        }
        return true;
    }
    public int getRandom() {
        return values.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()));
    }
}

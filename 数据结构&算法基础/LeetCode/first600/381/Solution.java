class RandomizedCollection {
    private final ArrayList<int[]> values = new ArrayList<>();
    private final Map<Integer, List<Integer>> ids = new HashMap<>();
    public boolean insert(int val) {
        var group = ids.computeIfAbsent(val, x -> new ArrayList<>());
        values.add(new int[] {val, group.size()});
        group.add(values.size() - 1);
        return group.size() == 1;
    }
    public boolean remove(int val) {
        var group = ids.get(val);
        if (group == null) return false;
        int k = group.remove(group.size() - 1);
        int[] tail = values.remove(values.size() - 1);
        if (k < values.size()) {
            values.set(k, tail);
            ids.get(tail[0]).set(tail[1], k);
        }
        if (group.isEmpty()) ids.remove(val);
        return true;
    }
    public int getRandom() {
        return values.get(
            java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()))[0];
    }
}

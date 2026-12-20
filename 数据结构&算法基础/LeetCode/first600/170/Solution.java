class TwoSum {
    private final Map<Long, Integer> count = new HashMap<>();
    public void add(int number) {
        count.merge((long) number, 1, Integer::sum);
    }
    public boolean find(int value) {
        for (var e : count.entrySet()) {
            long a = e.getKey(), b = value - a;
            if (a == b ? e.getValue() >= 2 : count.containsKey(b)) return true;
        }
        return false;
    }
}

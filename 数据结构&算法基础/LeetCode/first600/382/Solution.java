class Solution {
    private final ArrayList<Integer> values = new ArrayList<>();
    public Solution(ListNode head) {
        for (var p = head; p != null; p = p.next)
            values.add(p.val);
    }
    public int getRandom() {
        return values.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(values.size()));
    }
}

class Solution {
    public boolean hasCycle(ListNode head) {
        if (head == null) return false;
        ListNode fixed = head, probe = head.next;
        int span = 1, steps = 1;
        while (probe != null) {
            if (probe == fixed) return true;
            if (steps == span) {
                fixed = probe;
                span *= 2;
                steps = 0;
            }
            probe = probe.next;
            ++steps;
        }
        return false;
    }
}

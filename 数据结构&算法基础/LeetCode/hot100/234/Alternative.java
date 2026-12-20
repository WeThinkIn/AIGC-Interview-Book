class Solution {
    public boolean isPalindrome(ListNode head) {
        byte[] data = new byte[32];
        int used = 0;
        for (ListNode p = head; p != null; p = p.next) {
            if (used == data.length) data = Arrays.copyOf(data, used * 2);
            data[used++] = (byte) p.val;
        }
        for (int i = 0, j = used - 1; i < j; i++, j--)
            if (data[i] != data[j]) return false;
        return true;
    }
}

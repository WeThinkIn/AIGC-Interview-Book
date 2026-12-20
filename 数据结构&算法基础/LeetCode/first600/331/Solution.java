class Solution {
    public boolean isValidSerialization(String preorder) {
        int slots = 1;
        for (int i = 0; i < preorder.length(); i++) {
            if (i > 0 && preorder.charAt(i - 1) != ',') continue;
            if (slots == 0) return false;
            slots += preorder.charAt(i) == '#' ? -1 : 1;
        }
        return slots == 0;
    }
}

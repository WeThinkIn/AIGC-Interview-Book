class Solution {
    public boolean verifyPreorder(int[] preorder) {
        int size = 0;
        long low = (long) Integer.MIN_VALUE - 1;
        for (int x : preorder) {
            if (x <= low) return false;
            while (size > 0 && x > preorder[size - 1])
                low = preorder[--size];
            preorder[size++] = x;
        }
        return true;
    }
}

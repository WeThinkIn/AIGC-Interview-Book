class Solution {
public:
    bool verifyPreorder(vector<int>& preorder) {
        int size = 0;
        long long low = (long long)INT_MIN - 1;
        for (int x : preorder) {
            if (x <= low) return false;
            while (size > 0 && x > preorder[size - 1])
                low = preorder[--size];
            preorder[size++] = x;
        }
        return true;
    }
};

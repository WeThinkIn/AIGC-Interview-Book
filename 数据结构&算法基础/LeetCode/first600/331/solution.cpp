class Solution {
public:
    bool isValidSerialization(string preorder) {
        int slots = 1;
        for (int i = 0; i < preorder.size(); i++) {
            if (i > 0 && preorder[i - 1] != ',') continue;
            if (slots == 0) return false;
            slots += preorder[i] == '#' ? -1 : 1;
        }
        return slots == 0;
    }
};

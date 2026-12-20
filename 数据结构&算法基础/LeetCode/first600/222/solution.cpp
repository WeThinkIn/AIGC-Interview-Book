class Solution {
public:
    int countNodes(TreeNode* root) {
        int total = 0;
        while (root != nullptr) {
            int a = 0, b = 0;
            for (TreeNode* p = root->left; p != nullptr; p = p->left)
                a++;
            for (TreeNode* p = root->right; p != nullptr; p = p->left)
                b++;
            if (a == b) {
                total += 1 << a;
                root = root->right;
            } else {
                total += 1 << b;
                root = root->left;
            }
        }
        return total;
    }
};

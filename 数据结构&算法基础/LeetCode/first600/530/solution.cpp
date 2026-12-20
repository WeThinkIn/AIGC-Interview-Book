class Solution {
public:
    int getMinimumDifference(TreeNode* root) {
        int prev = 0, best = INT_MAX;
        bool first = true;
        while (root != nullptr) {
            if (root->left != nullptr) {
                TreeNode* p = root->left;
                while (p->right != nullptr && p->right != root)
                    p = p->right;
                if (p->right == nullptr) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            if (!first) best = min(best, root->val - prev);
            prev = root->val;
            first = false;
            root = root->right;
        }
        return best;
    }
};

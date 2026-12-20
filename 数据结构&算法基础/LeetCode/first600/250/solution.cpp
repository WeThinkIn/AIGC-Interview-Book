class Solution {
public:
    int countUnivalSubtrees(TreeNode* root) {
        int count = 0;
        auto test = [&](auto&& self, TreeNode* p) -> bool {
            if (!p) return true;
            bool a = self(self, p->left), b = self(self, p->right);
            if (!a || !b || (p->left && p->left->val != p->val) ||
                (p->right && p->right->val != p->val))
                return false;
            count++;
            return true;
        };
        test(test, root);
        return count;
    }
};

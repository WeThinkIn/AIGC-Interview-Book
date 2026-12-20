class Solution {
public:
    int findTilt(TreeNode* root) {
        int ans = 0;
        auto sum = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return 0;
            int left = self(self, p->left), right = self(self, p->right);
            ans += abs(left - right);
            return p->val + left + right;
        };
        sum(sum, root);
        return ans;
    }
};

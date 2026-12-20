class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, int>> stack{{root, 1}};
        int depth = 0;
        while (!stack.empty()) {
            auto [u, d] = stack.back();
            stack.pop_back();
            depth = max(depth, d);
            if (u->left) stack.emplace_back(u->left, d + 1);
            if (u->right) stack.emplace_back(u->right, d + 1);
        }
        return depth;
    }
};

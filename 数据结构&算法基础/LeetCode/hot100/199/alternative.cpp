class Solution {
public:
    vector<int> rightSideView(TreeNode* root) {
        vector<int> result;
        if (!root) return result;
        vector<pair<TreeNode*, int>> stack{{root, 0}};
        while (!stack.empty()) {
            auto [p, d] = stack.back();
            stack.pop_back();
            if (result.size() == d) result.push_back(p->val);
            if (p->left) stack.emplace_back(p->left, d + 1);
            if (p->right) stack.emplace_back(p->right, d + 1);
        }
        return result;
    }
};

class Solution {
public:
    vector<vector<int>> levelOrder(TreeNode* root) {
        vector<vector<int>> rows;
        if (!root) return rows;
        vector<pair<TreeNode*, size_t>> todo{{root, 0}};
        while (!todo.empty()) {
            auto [node, depth] = todo.back();
            todo.pop_back();
            if (rows.size() == depth) rows.emplace_back();
            rows[depth].push_back(node->val);
            if (node->right) todo.emplace_back(node->right, depth + 1);
            if (node->left) todo.emplace_back(node->left, depth + 1);
        }
        return rows;
    }
};

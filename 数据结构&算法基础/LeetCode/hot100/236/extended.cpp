class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        vector<TreeNode*> pending;
        TreeNode* answer = nullptr;
        size_t depth = 0;
        while (root) {
            if (root == p || root == q) {
                if (answer) return answer;
                answer = root;
                depth = pending.size();
            }
            if (root->left) {
                if (root->right) pending.push_back(root);
                root = root->left;
            } else if (root->right) {
                root = root->right;
            } else {
                if (pending.empty()) break;
                TreeNode* fork = pending.back();
                pending.pop_back();
                if (answer && pending.size() < depth) {
                    answer = fork;
                    depth = pending.size();
                }
                root = fork->right;
            }
        }
        return nullptr;
    }
};

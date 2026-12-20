class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> out;
        vector<TreeNode*> path;
        while (root || !path.empty()) {
            while (root) {
                path.push_back(root);
                root = root->left;
            }
            root = path.back();
            path.pop_back();
            out.push_back(root->val);
            root = root->right;
        }
        return out;
    }
};

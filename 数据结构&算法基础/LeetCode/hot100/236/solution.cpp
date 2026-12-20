class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        unordered_map<TreeNode*, TreeNode*> parent{{root, nullptr}};
        vector<TreeNode*> todo{root};
        while (!parent.count(p) || !parent.count(q)) {
            auto x = todo.back();
            todo.pop_back();
            for (auto y : {x->left, x->right})
                if (y) {
                    parent[y] = x;
                    todo.push_back(y);
                }
        }
        unordered_set<TreeNode*> path;
        for (auto x = p; x; x = parent[x]) path.insert(x);
        while (!path.count(q)) q = parent[q];
        return q;
    }
};

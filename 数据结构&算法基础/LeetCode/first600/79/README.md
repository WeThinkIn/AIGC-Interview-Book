# 79. 单词搜索

中等 · 算法 · [原题](https://leetcode.cn/problems/word-search/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../78/README.md) · [下一题](../80/README.md)

在字符矩阵中沿上下左右拼出目标词，同一路径不能重复经过同一个格子。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764029421/) | 90/90 | 0 ms | 100.00% | 19.3 MB | 49.19% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764170751/) | 90/90 | 0 ms | 100.00% | 10.4 MB | 78.75% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764170783/) | 90/90 | 0 ms | 100.00% | 42.4 MB | 40.94% |

</div>

## 在当前路径内标记访问并回滚

先检查字符总量，缺少任何字符都可直接失败。若末字符更少见就反向搜索。命中当前字符后暂时把该格写成 None，仅在递归返回时恢复原字符。

### 为什么成立

网格的邻接关系是双向的，反转一条合法路径仍然合法。路径标记排除所有已用格，恢复后不影响别的分支。首步最多四个方向，后续至少不能退回上一个格子。L 为词长，d 为不同字符数。

时间复杂度为 `O(mn·3ᴸ)`，辅助空间为 `O(L + d)`。

### 边界条件

即使已经找到一条成功路径也要恢复网格。只检查频次不足以证明存在路径，还要验证实际相邻关系。

### Python 3

```python
from collections import Counter


class Solution:
    def exist(self, board, word):
        m, n = len(board), len(board[0])
        if len(word) > m * n:
            return False
        counts = Counter(ch for row in board for ch in row)
        if Counter(word) - counts:
            return False
        if counts[word[0]] > counts[word[-1]]:
            word = word[::-1]

        def search(r, c, k):
            if board[r][c] != word[k]:
                return False
            if k + 1 == len(word):
                return True
            board[r][c] = None
            ok = (
                (r > 0 and search(r - 1, c, k + 1))
                or (r + 1 < m and search(r + 1, c, k + 1))
                or (c > 0 and search(r, c - 1, k + 1))
                or (c + 1 < n and search(r, c + 1, k + 1))
            )
            board[r][c] = word[k]
            return ok

        return any(search(i, j, 0) for i in range(m) for j in range(n))
```

## C++ 与 Java 的实现细节

先按频次排除字符不足的情况，再从首尾字符中更稀少的一端出发。搜索返回前恢复原格。单词长度为 L 时，最坏时间 O(mn·3ᴸ)，栈空间 O(L)。

### C++

```cpp
class Solution {
public:
    bool exist(vector<vector<char>>& board, string word) {
        int m = board.size(), n = board[0].size();
        if (word.size() > m * n) return false;
        int count[128] = {};
        for (auto& row : board)
            for (char c : row) count[c]++;
        bool flip = count[word.front()] > count[word.back()];
        for (char c : word)
            if (--count[c] < 0) return false;
        if (flip) reverse(word.begin(), word.end());
        auto search = [&](auto&& self, int i, int j, int k) -> bool {
            if (i < 0 || i >= m || j < 0 || j >= n || board[i][j] != word[k]) return false;
            if (k + 1 == word.size()) return true;
            board[i][j] = 0;
            bool ok = self(self, i + 1, j, k + 1) || self(self, i - 1, j, k + 1) ||
                      self(self, i, j + 1, k + 1) || self(self, i, j - 1, k + 1);
            board[i][j] = word[k];
            return ok;
        };
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (search(search, i, j, 0)) return true;
        return false;
    }
};
```

### Java

```java
class Solution {
    private boolean search(char[][] b, int i, int j, String s, int k) {
        if (i < 0 || i >= b.length || j < 0 || j >= b[0].length || b[i][j] != s.charAt(k))
            return false;
        if (k + 1 == s.length())
            return true;
        b[i][j] = 0;
        boolean ok = search(b, i + 1, j, s, k + 1) || search(b, i - 1, j, s, k + 1)
            || search(b, i, j + 1, s, k + 1) || search(b, i, j - 1, s, k + 1);
        b[i][j] = s.charAt(k);
        return ok;
    }
    public boolean exist(char[][] board, String word) {
        if (word.length() > board.length * board[0].length)
            return false;
        int[] count = new int[128];
        for (char[] row : board)
            for (char c : row) count[c]++;
        if (count[word.charAt(0)] > count[word.charAt(word.length() - 1)])
            word = new StringBuilder(word).reverse().toString();
        for (int i = 0; i < word.length(); i++)
            if (--count[word.charAt(i)] < 0)
                return false;
        for (int i = 0; i < board.length; i++)
            for (int j = 0; j < board[0].length; j++)
                if (search(board, i, j, word, 0))
                    return true;
        return false;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

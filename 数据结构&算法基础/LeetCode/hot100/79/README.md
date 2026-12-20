# 79. 单词搜索

Hot 100 · 第 60 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/word-search/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../22/README.md) · [下一题](../131/README.md)

判断能否在字符矩阵中沿一条相邻格子组成的路径拼出目标单词。

**数据范围与要求**　棋盘行列各为 1 到 6，单词长度为 1 到 15，字母区分大小写。单次匹配只能走上下左右四个方向，每格最多用一次。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764029421/) | 90/90 | 0 ms | 100.00% | 19.3 MB | 49.19% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764233439/) | 90/90 | 1 ms | 96.91% | 19.3 MB | 47.84% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764170751/) | 90/90 | 0 ms | 100.00% | 10.4 MB | 78.75% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764233481/) | 90/90 | 0 ms | 100.00% | 10.9 MB | 51.27% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764170783/) | 90/90 | 0 ms | 100.00% | 42.4 MB | 40.94% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/word-search/submissions/764233510/) | 90/90 | 0 ms | 100.00% | 42.4 MB | 34.82% |

</div>

## 在当前路径内标记访问并回滚

先检查字符总量，缺少任何字符都可直接失败。若末字符更少见就反向搜索。命中当前字符后暂时把该格写成 None，仅在递归返回时恢复原字符。

### 手推一例

输入为 `board = [["A","B"],["A","C"]]`，`word = "ABA"`。

输出 `false`。

从左上角的 A 可以走到 B，但另一个 A 与 B 只在对角线上相邻。若走回起点就会重复使用同一个格子，因而无法拼出目标词。

### 为什么成立

网格的邻接关系是双向的，反转一条合法路径仍然合法。路径标记排除所有已用格，恢复后不影响别的分支。首步最多四个方向，后续至少不能退回上一个格子。L 为词长，d 为不同字符数。

时间复杂度为 `O(mn·3ᴸ)`，辅助空间为 `O(L + d)`。

### 边界条件

即使已经找到一条成功路径也要恢复网格。只检查频次不足以证明存在路径，还要验证实际相邻关系。

### 如何选解法

先核对字符数量，若某个字母不足便可立即失败。还可以从单词中较少见的一端出发，减少起点数。本题最多 36 个格子，一个 64 位掩码足以表示访问集合。若扩大网格，必须同步扩展状态表示或改成逐格标记。

### Python 3 · 基础解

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

## Python 3 · 把可走位置压成位集合

题设网格最多 36 格。预先保存每个字母出现的位置及每格相邻的位置。搜索时把邻格、下一个字母所在位置、未访问位置三个集合取交集，只递归合法候选。若某种字母总量不足可提前失败。设单词长度 L，时间上界 O(mn·3ᴸ)，辅助空间 O(mn+L)，不改写网格。

### Python 3 · 对照解

```python
from collections import Counter


class Solution:
    def exist(self, board, word):
        m, n = len(board), len(board[0])
        if len(word) > m * n:
            return False
        cells = {}
        adj = []
        for r, row in enumerate(board):
            for c, ch in enumerate(row):
                i = r * n + c
                b = 1 << i
                cells[ch] = cells.get(ch, 0) | b
                edges = 0
                if r:
                    edges |= b >> n
                if r + 1 < m:
                    edges |= b << n
                if c:
                    edges |= b >> 1
                if c + 1 < n:
                    edges |= b << 1
                adj.append(edges)
        for letter, num in Counter(word).items():
            if cells.get(letter, 0).bit_count() < num:
                return False
        if cells[word[0]].bit_count() > cells[word[-1]].bit_count():
            word = word[::-1]
        allowed = [cells[x] for x in word]

        def search(options, k, used):
            if k + 1 == len(allowed):
                return options != 0
            while options:
                step = options & -options
                options ^= step
                following = adj[step.bit_length() - 1] & allowed[k + 1] & ~used
                if following and search(following, k + 1, used | step):
                    return True
            return False

        return search(allowed[0], 0, 0)
```

## C++ 与 Java 的实现细节

先按频次排除字符不足的情况，再从首尾字符中更稀少的一端出发。搜索返回前恢复原格。单词长度为 L 时，最坏时间 O(mn·3ᴸ)，栈空间 O(L)。

### C++ · 基础解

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

## C++ · 把可走位置压成位集合

题设网格最多 36 格。预先保存每个字母出现的位置及每格相邻的位置。搜索时把邻格、下一个字母所在位置、未访问位置三个集合取交集，只递归合法候选。若某种字母总量不足可提前失败。设单词长度 L，时间上界 O(mn·3ᴸ)，辅助空间 O(mn+L)，不改写网格。

### C++ · 对照解

```cpp
class Solution {
public:
    bool exist(vector<vector<char>>& board, string word) {
        using Bits = unsigned long long;
        int m = board.size(), n = board[0].size();
        if (word.size() > m * n) return false;
        Bits mask[128] = {};
        int count[128] = {};
        vector<Bits> adj(m * n);
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++) {
                int pos = r * n + c;
                Bits b = 1ULL << pos;
                mask[board[r][c]] |= b;
                ++count[board[r][c]];
                if (r) adj[pos] |= b >> n;
                if (r + 1 < m) adj[pos] |= b << n;
                if (c) adj[pos] |= b >> 1;
                if (c + 1 < n) adj[pos] |= b << 1;
            }
        if (count[word[0]] > count[word.back()]) reverse(word.begin(), word.end());
        for (char c : word)
            if (--count[c] < 0) return false;
        auto visit = [&](auto&& self, Bits options, int k, Bits used) -> bool {
            if (k + 1 == word.size()) return options != 0;
            while (options) {
                Bits bit = options & -options;
                options ^= bit;
                Bits next = adj[__builtin_ctzll(bit)] & mask[word[k + 1]] & ~used;
                if (next && self(self, next, k + 1, used | bit)) return true;
            }
            return false;
        };
        return visit(visit, mask[word[0]], 0, 0);
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 把可走位置压成位集合

题设网格最多 36 格。预先保存每个字母出现的位置及每格相邻的位置。搜索时把邻格、下一个字母所在位置、未访问位置三个集合取交集，只递归合法候选。若某种字母总量不足可提前失败。设单词长度 L，时间上界 O(mn·3ᴸ)，辅助空间 O(mn+L)，不改写网格。

### Java · 对照解

```java
class Solution {
    private boolean visit(long options, int pos, long used, long[] letters, long[] adjacent) {
        if (pos + 1 == letters.length) return options != 0;
        while (options != 0) {
            long step = options & -options;
            options ^= step;
            long next = adjacent[Long.numberOfTrailingZeros(step)] & letters[pos + 1] & ~used;
            if (next != 0 && visit(next, pos + 1, used | step, letters, adjacent)) return true;
        }
        return false;
    }
    public boolean exist(char[][] board, String word) {
        int m = board.length, n = board[0].length;
        if (word.length() > m * n) return false;
        long[] adjacent = new long[m * n], present = new long[128];
        int[] count = new int[128];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int p = i * n + j;
                long b = 1L << p;
                present[board[i][j]] |= b;
                count[board[i][j]]++;
                if (i > 0) adjacent[p] |= b >>> n;
                if (i + 1 < m) adjacent[p] |= b << n;
                if (j > 0) adjacent[p] |= b >>> 1;
                if (j + 1 < n) adjacent[p] |= b << 1;
            }
        int size = word.length();
        boolean flip = count[word.charAt(0)] > count[word.charAt(size - 1)];
        long[] allowed = new long[size];
        for (int i = 0; i < size; i++) {
            char c = word.charAt(flip ? size - 1 - i : i);
            if (--count[c] < 0) return false;
            allowed[i] = present[c];
        }
        return visit(allowed[0], 0, 0L, allowed, adjacent);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 17,304 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 79` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

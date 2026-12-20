# 72. 编辑距离

Hot 100 · 第 95 题 · 多维动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/edit-distance/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../1143/README.md) · [下一题](../136/README.md)

求把一个单词改成另一个单词的最少编辑步数。

**数据范围与要求**　两个单词分别含 0 到 500 个小写英文字母。插入、删除、替换一个字符各算一步，允许其中一个或两个单词为空。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 3.52 个百分点，内存击败率低 4.50 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 7.00 个百分点，内存击败率低 1.41 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764031066/) | 1149/1149 | 28 ms | 96.47% | 19 MB | 98.61% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764232769/) | 1149/1149 | 4 ms | 99.99% | 19.2 MB | 94.11% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764170197/) | 1149/1149 | 3 ms | 97.00% | 10.2 MB | 94.00% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764232801/) | 1149/1149 | 1 ms | 97.98% | 10 MB | 98.31% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764170238/) | 1149/1149 | 4 ms | 92.69% | 43.7 MB | 97.12% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764232831/) | 1149/1149 | 3 ms | 99.69% | 43.9 MB | 95.71% |

</div>

## 一行数组保留编辑距离的三种前驱

让较短字符串作为列。更新当前格前把原 dp[j] 存为上方旧值，diag 保存上一轮左上角。字符相同时沿用左上角，否则取上方、左方、左上方的最小代价加一。

### 手推一例

输入为 `word1 = "kitten"`，`word2 = "sitting"`。

输出 `3`。

先把 k 换成 s，再把 e 换成 i，最后补上 g，得到 sitting。编辑距离表最后一格为 3，说明没有少于三步的修改方案。

### 为什么成立

最后一步只能是删除原字符、补入目标字符或替换末字符，分别对应三种更短的前缀。末字符相同时存在无需改动它的最优方案。原行左上值在覆盖前单独保存即可压缩空间。

时间复杂度为 `O(mn)`，辅助空间为 `O(min(m,n))`。

### 边界条件

初始化第 0 行和第 0 列为前缀长度。空串到非空串的距离等于后者长度。

### 如何选解法

标准动态规划只需上一行和左上角的旧值。长公共前缀与后缀可以先剥去，减少后面的矩形状态数。Myers 位向量适用于单位代价编辑距离，能同时更新一串位置。若替换的代价改为 2，就要重推位运算或改回逐格转移。

### Python 3 · 基础解

```python
class Solution:
    def minDistance(self, word1, word2):
        if len(word1) < len(word2):
            word1, word2 = word2, word1
        dp = list(range(len(word2) + 1))
        for i, a in enumerate(word1, 1):
            diag, dp[0] = dp[0], i
            for j, b in enumerate(word2, 1):
                up = dp[j]
                dp[j] = diag if a == b else min(diag, up, dp[j - 1]) + 1
                diag = up
        return dp[-1]
```

## Python 3 · 用 Myers 位向量并行更新编辑距离

以较短串为模式串，相邻前缀的编辑距离至多相差一。用两个位集合记录竖直方向上差为 +1 和 −1 的位置。每读一个字符，匹配位和加法的进位共同确定可沿对角线延续的位置，再由水平增减位的最高位调整最后一格的距离。将水平差左移一位并补上首列的边界条件后，得到下一轮的竖直差。短串长 m，长串长 n，机器字宽 w，固定字母表时最坏时间 O((m+n)⌈m/w⌉)，辅助空间 O(⌈m/w⌉)。空模式串直接返回另一串长度。

### Python 3 · 对照解

```python
class Solution:
    def minDistance(self, word1, word2):
        if len(word1) > len(word2):
            word1, word2 = word2, word1
        m = len(word1)
        if not m:
            return len(word2)
        positions = {}
        for i, c in enumerate(word1):
            positions[c] = positions.get(c, 0) | (1 << i)
        mask = (1 << m) - 1
        high = 1 << (m - 1)
        positive, negative = mask, 0
        distance = m
        for ch in word2:
            matches = positions.get(ch, 0)
            vertical = matches | negative
            horizontal = (((matches & positive) + positive) ^ positive) | matches
            plus = negative | ~(horizontal | positive)
            minus = positive & horizontal
            if plus & high:
                distance += 1
            if minus & high:
                distance -= 1
            plus = (plus << 1) | 1
            minus <<= 1
            positive = (minus | ~(vertical | plus)) & mask
            negative = plus & vertical
        return distance
```

## C++ 与 Java 的实现细节

让短字符串对应滚动数组。覆盖前暂存左上角的旧值，就能同时取得插入、删除、替换的三个前驱。时间 O(mn)，空间 O(min(m,n))。

### C++ · 基础解

```cpp
class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) return minDistance(word2, word1);
        int n = word2.size();
        vector<int> dp(n + 1);
        for (int j = 0; j <= n; j++) dp[j] = j;
        for (int i = 1; i <= word1.size(); i++) {
            int diag = dp[0];
            dp[0] = i;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = word1[i - 1] == word2[j - 1] ? diag : 1 + min(diag, min(dp[j - 1], up));
                diag = up;
            }
        }
        return dp[n];
    }
};
```

## C++ · 先跳过相同前后缀，再计算剩余部分

相同的末字符可以在最优编辑序列中直接对齐，反转两个字符串后同一结论也适用于首字符。先把相同的首尾区间去掉，再按行计算中间的编辑距离。若剩余长度为 a、b，时间 O(m+n+ab)，不计输入的辅助空间 O(min(a,b)+1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) swap(word1, word2);
        int m = word1.size(), n = word2.size(), lo = 0;
        while (lo < n && word1[lo] == word2[lo])
            ++lo;
        while (n > lo && word1[m - 1] == word2[n - 1]) {
            --m;
            --n;
        }
        if (n == lo) return m - lo;
        int width = n - lo;
        vector<int> cost(width + 1);
        iota(cost.begin(), cost.end(), 0);
        for (int i = lo; i < m; i++) {
            int last = cost[0]++;
            for (int j = 1; j <= width; j++) {
                int up = cost[j];
                if (word1[i] == word2[lo + j - 1])
                    cost[j] = last;
                else
                    cost[j] = 1 + min(last, min(up, cost[j - 1]));
                last = up;
            }
        }
        return cost[width];
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length())
            return minDistance(word2, word1);
        int n = word2.length();
        int[] dp = new int[n + 1];
        for (int j = 0; j <= n; j++) dp[j] = j;
        for (int i = 1; i <= word1.length(); i++) {
            int diag = dp[0];
            dp[0] = i;
            for (int j = 1; j <= n; j++) {
                int up = dp[j];
                dp[j] = word1.charAt(i - 1) == word2.charAt(j - 1)
                    ? diag
                    : 1 + Math.min(diag, Math.min(dp[j - 1], up));
                diag = up;
            }
        }
        return dp[n];
    }
}
```

## Java · 先跳过相同前后缀，再计算剩余部分

相同的末字符可以在最优编辑序列中直接对齐，反转两个字符串后同一结论也适用于首字符。先把相同的首尾区间去掉，再按行计算中间的编辑距离。若剩余长度为 a、b，时间 O(m+n+ab)，不计输入的辅助空间 O(min(a,b)+1)。

### Java · 对照解

```java
class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length()) {
            String t = word1;
            word1 = word2;
            word2 = t;
        }
        int m = word1.length(), n = word2.length(), lo = 0;
        while (lo < n && word1.charAt(lo) == word2.charAt(lo))
            ++lo;
        while (n > lo && word1.charAt(m - 1) == word2.charAt(n - 1)) {
            --m;
            --n;
        }
        if (n == lo) return m - lo;
        int width = n - lo;
        int[] cost = new int[width + 1];
        for (int j = 1; j <= width; j++)
            cost[j] = j;
        for (int i = lo; i < m; i++) {
            int diag = cost[0]++;
            char c = word1.charAt(i);
            for (int j = 1; j <= width; j++) {
                int up = cost[j];
                if (c == word2.charAt(lo + j - 1))
                    cost[j] = diag;
                else
                    cost[j] = 1 + Math.min(diag, Math.min(up, cost[j - 1]));
                diag = up;
            }
        }
        return cost[width];
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 961 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 72` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

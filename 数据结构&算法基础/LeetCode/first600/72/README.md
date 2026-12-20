# 72. 编辑距离

中等 · 算法 · [原题](https://leetcode.cn/problems/edit-distance/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../71/README.md) · [下一题](../73/README.md)

插入、删除或替换一个字符均花费一步，求把一个单词改成另一个单词的最少步数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764031066/) | 1149/1149 | 28 ms | 96.47% | 19 MB | 98.61% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764170197/) | 1149/1149 | 3 ms | 97.00% | 10.2 MB | 94.00% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/edit-distance/submissions/764170238/) | 1149/1149 | 4 ms | 92.69% | 43.7 MB | 97.12% |

</div>

## 一行数组保留编辑距离的三种前驱

让较短字符串作为列。更新当前格前把原 dp[j] 存为上方旧值，diag 保存上一轮左上角。字符相同时沿用左上角，否则取上方、左方、左上方的最小代价加一。

### 为什么成立

最后一步只能是删除原字符、补入目标字符或替换末字符，分别对应三种更短的前缀。末字符相同时存在无需改动它的最优方案。原行左上值在覆盖前单独保存即可压缩空间。

时间复杂度为 `O(mn)`，辅助空间为 `O(min(m,n))`。

### 边界条件

初始化第 0 行和第 0 列为前缀长度。空串到非空串的距离等于后者长度。

### Python 3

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

## C++ 与 Java 的实现细节

让短字符串对应滚动数组。覆盖前暂存左上角的旧值，就能同时取得插入、删除、替换的三个前驱。时间 O(mn)，空间 O(min(m,n))。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

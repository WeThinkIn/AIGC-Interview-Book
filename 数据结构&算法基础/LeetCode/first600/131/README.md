# 131. 分割回文串

中等 · 算法 · [原题](https://leetcode.cn/problems/palindrome-partitioning/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../130/README.md) · [下一题](../132/README.md)

将字符串切成若干非空回文串，列出所有切分方案。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764029485/) | 32/32 | 28 ms | 99.58% | 33.9 MB | 5.12% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764172050/) | 32/32 | 40 ms | 90.42% | 52.4 MB | 84.22% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764172096/) | 32/32 | 8 ms | 89.85% | 64.1 MB | 52.80% |

</div>

## 先枚举回文区间，再按起点选择下一段

分别围绕单个字符和两个字符之间的位置向外扩展，记录每个起点可用的右端点。回溯时只枚举从当前切点出发的回文区间。

### 为什么成立

每个非空回文区间有唯一的奇数或偶数中心，扩展过程会准确找到它。每种分割由从 0 走到 n 的一串端点唯一确定，因此逐段搜索能得到所有答案。

时间复杂度为 `O(n² + n·2ⁿ) 上界`，辅助空间为 `O(n²) 不含输出`。

### 边界条件

输入 aab 可以切成 a、a、b 或 aa、b。只做奇数中心扩展会漏掉第二种。大量相同字符会让输出本身呈指数增长。

### Python 3

```python
class Solution:
    def partition(self, s):
        n = len(s)
        endings = [[] for _ in s]
        for center in range(n):
            for lo, hi in ((center, center), (center, center + 1)):
                while lo >= 0 and hi < n and s[lo] == s[hi]:
                    endings[lo].append(hi + 1)
                    lo -= 1
                    hi += 1
        result, path = [], []

        def visit(start):
            if start == n:
                result.append(path.copy())
                return
            for end in endings[start]:
                path.append(s[start:end])
                visit(end)
                path.pop()

        visit(0)
        return result
```

## C++ 与 Java 的实现细节

先逆序填表判定每个区间是否回文，再从尚未切分的位置只沿回文区间向下搜索。最坏时间 O(n·2ⁿ)，辅助空间 O(n²)。

### C++

```cpp
class Solution {
public:
    vector<vector<string>> partition(string s) {
        int n = s.size();
        vector<vector<char>> pal(n, vector<char>(n));
        for (int i = n - 1; i >= 0; i--)
            for (int j = i; j < n; j++)
                pal[i][j] = s[i] == s[j] && (j - i < 2 || pal[i + 1][j - 1]);
        vector<vector<string>> out;
        vector<string> path;
        auto dfs = [&](auto&& self, int i) -> void {
            if (i == n) {
                out.push_back(path);
                return;
            }
            for (int j = i; j < n; j++)
                if (pal[i][j]) {
                    path.push_back(s.substr(i, j - i + 1));
                    self(self, j + 1);
                    path.pop_back();
                }
        };
        dfs(dfs, 0);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void split(
        String s, int i, boolean[][] pal, List<String> path, List<List<String>> out) {
        if (i == s.length()) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int j = i; j < s.length(); j++)
            if (pal[i][j]) {
                path.add(s.substring(i, j + 1));
                split(s, j + 1, pal, path, out);
                path.remove(path.size() - 1);
            }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        boolean[][] pal = new boolean[n][n];
        for (int i = n - 1; i >= 0; i--)
            for (int j = i; j < n; j++)
                pal[i][j] = s.charAt(i) == s.charAt(j) && (j - i < 2 || pal[i + 1][j - 1]);
        List<List<String>> out = new ArrayList<>();
        split(s, 0, pal, new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

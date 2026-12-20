# 131. 分割回文串

Hot 100 · 第 61 题 · 回溯

中等 · 算法 · [原题](https://leetcode.cn/problems/palindrome-partitioning/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../79/README.md) · [下一题](../51/README.md)

将字符串切成若干非空回文串，列出所有切分方案。

**数据范围与要求**　输入包含 1 到 16 个小写英文字母。每一段必须非空且为回文。16 个字母都相同时，15 个切分位置可以独立选择，最多得到 32,768 种分法。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[第三解](Extended.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764029485/) | 32/32 | 28 ms | 99.58% | 33.9 MB | 5.12% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764234541/) | 32/32 | 26 ms | 99.88% | 34.4 MB | 5.25% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764172050/) | 32/32 | 40 ms | 90.42% | 52.4 MB | 84.22% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764234568/) | 32/32 | 38 ms | 94.66% | 51.1 MB | 99.90% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764172096/) | 32/32 | 8 ms | 89.85% | 64.1 MB | 52.80% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764234599/) | 32/32 | 10 ms | 26.29% | 64.1 MB | 65.62% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning/submissions/764237705/) | 32/32 | 7 ms | 99.85% | 58.4 MB | 99.98% |

</div>

## 先枚举回文区间，再按起点选择下一段

分别围绕单个字符和两个字符之间的位置向外扩展，记录每个起点可用的右端点。回溯时只枚举从当前切点出发的回文区间。

### 手推一例

输入为 `s = "aab"`。

一种合法输出 `[["a","a","b"],["aa","b"]]`。

第一个回文串可以是 a 或 aa。取 a 后，余下 ab 只能拆成两个字符。取 aa 后只剩 b。整个 aab 首尾不同，不可能独立成段。

### 为什么成立

每个非空回文区间有唯一的奇数或偶数中心，扩展过程会准确找到它。每种分割由从 0 走到 n 的一串端点唯一确定，因此逐段搜索能得到所有答案。

时间复杂度为 `O(n² + n·2ⁿ) 上界`，辅助空间为 `O(n²) 不含输出`。

### 边界条件

输入 aab 可以切成 a、a、b 或 aa、b。只做奇数中心扩展会漏掉第二种。大量相同字符会让输出本身呈指数增长。

### 如何选解法

全由同一个字符组成时，相邻字符之间的每道缝都可切可不切，长度 n 会产生 2ⁿ⁻¹ 种分法。回文表或中心扩展可以避免反复验证同一子串。缓存所有后缀分法可以复用结果，但会额外保留许多中间列表。

### Python 3 · 基础解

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

## Python 3 · 从空后缀向前拼接回文切分

先按起点从后向前计算回文区间。若 s[i:j] 是回文，将它接到 s[j:] 的每个切分方案前面。按第一个切点划分，所有方案互不重复。回文表需要 O(n²) 时间与空间。若中间及最终方案共含 S 个字符串引用，子串复制的开销上界为 O(n³)，总时间和空间至多 O(n³+S)。

### Python 3 · 对照解

```python
class Solution:
    def partition(self, s):
        n = len(s)
        pal = [[False] * n for _ in s]
        ways = [[] for _ in range(n + 1)]
        ways[n] = [[]]
        for i in range(n - 1, -1, -1):
            for j in range(i, n):
                if s[i] == s[j] and (j - i <= 1 or pal[i + 1][j - 1]):
                    pal[i][j] = True
                    head = s[i : j + 1]
                    ways[i].extend([head] + tail for tail in ways[j + 1])
        return ways[0]
```

## C++ 与 Java 的实现细节

先逆序填表判定每个区间是否回文，再从尚未切分的位置只沿回文区间向下搜索。最坏时间 O(n·2ⁿ)，辅助空间 O(n²)。

### C++ · 基础解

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

## C++ · 从回文中心扩展出所有可行切点

分别枚举奇数长度和偶数长度的回文中心，记录每个起点可达的下一位置。枚举切分时只走这些合法边。若有 P 个回文区间、K 个完整切分，时间 O(n+P+nK)，不计输出的辅助空间 O(n+P)。当回文区间较少时可省去大小为 n² 的稠密表。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<vector<string>> partition(string s) {
        int n = s.size();
        vector<vector<int>> ends(n);
        for (int center = 0; center < n; center++)
            for (int k = 0; k <= 1; k++) {
                for (int i = center, j = center + k; i >= 0 && j < n && s[i] == s[j]; --i, ++j)
                    ends[i].push_back(j + 1);
            }
        vector<vector<string>> out;
        vector<string> path;
        auto split = [&](auto&& self, int i) -> void {
            if (i == n) {
                out.push_back(path);
                return;
            }
            for (int end : ends[i]) {
                path.emplace_back(s, i, end - i);
                self(self, end);
                path.pop_back();
            }
        };
        split(split, 0);
        return out;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 从回文中心扩展出所有可行切点

分别枚举奇数长度和偶数长度的回文中心，记录每个起点可达的下一位置。枚举切分时只走这些合法边。若有 P 个回文区间、K 个完整切分，时间 O(n+P+nK)，不计输出的辅助空间 O(n+P)。当回文区间较少时可省去大小为 n² 的稠密表。

### Java · 对照解

```java
class Solution {
    private void split(
        String s, List<List<Integer>> ends, int i, List<String> path, List<List<String>> out) {
        if (i == s.length()) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int end : ends.get(i)) {
            path.add(s.substring(i, end));
            split(s, ends, end, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        List<List<Integer>> ends = new ArrayList<>();
        for (int i = 0; i < n; i++)
            ends.add(new ArrayList<>());
        for (int center = 0; center < n; center++)
            for (int k = 0; k <= 1; k++) {
                for (int i = center, j = center + k; i >= 0 && j < n && s.charAt(i) == s.charAt(j);
                    --i, ++j)
                    ends.get(i).add(j + 1);
            }
        List<List<String>> out = new ArrayList<>();
        split(s, ends, 0, new ArrayList<>(), out);
        return out;
    }
}
```

## Java · 复用回文片段，用位掩码枚举切分终点

同一段回文可能在许多前缀方案之后反复出现。按起点从右向左填表，每个回文区间只构造一次字符串，另用整数的第 j 位记录终点 j 是否可选。递归时只枚举置位位置，走到串尾再复制本次路径中的字符串引用。长度不超过 16，全部终点放得下。设 N 是所有结果的片段总数，预先复制回文字符最坏 O(n³)，整个过程时间 O(n³+N)，除返回结果外辅助空间 O(n²)，另有最多 O(n³) 个字符由不可变字符串与输出共享。

### Java · 第三解

```java
class Solution {
    private void visit(int start, int depth, String[][] words, int[] ends, String[] path,
        List<List<String>> answers) {
        if (start == path.length) {
            answers.add(Arrays.asList(Arrays.copyOf(path, depth)));
            return;
        }
        for (int bits = ends[start]; bits != 0; bits &= bits - 1) {
            int j = Integer.numberOfTrailingZeros(bits);
            path[depth] = words[start][j];
            visit(j + 1, depth + 1, words, ends, path, answers);
        }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        String[][] words = new String[n][n];
        int[] ends = new int[n];
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i; j < n; ++j) {
                if (s.charAt(i) == s.charAt(j) && (j - i < 2 || words[i + 1][j - 1] != null)) {
                    ends[i] |= 1 << j;
                    words[i][j] = s.substring(i, j + 1);
                }
            }
        }
        List<List<String>> result = new ArrayList<>();
        visit(0, 0, words, ends, new String[n], result);
        return result;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 510 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 131` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

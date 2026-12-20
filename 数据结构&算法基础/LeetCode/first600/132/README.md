# 132. 分割回文串 II

困难 · 算法 · [原题](https://leetcode.cn/problems/palindrome-partitioning-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../131/README.md) · [下一题](../133/README.md)

使每段都是回文，求分割整个字符串需要的最少切分次数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/palindrome-partitioning-ii/submissions/764037780/) | 37/37 | 350 ms | 90.93% | 19.1 MB | 91.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从回文中心向两边扩展并松弛前缀切分数

依次扫描奇数和偶数回文中心。发现一段回文时，使用其左边前缀的最少切分数加一更新当前右端。

### 为什么成立

开始处理一段回文时，左侧前缀中所有可能的末段中心都更靠左，已经处理完毕。枚举全部回文中心就覆盖了每一个可能的末段。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

把空前缀的代价设为负一，这样从首字符开始的回文不需要额外切一刀。

### Python 3

```python
class Solution:
    def minCut(self, s):
        n = len(s)
        if s == s[::-1]:
            return 0
        cuts = list(range(-1, n))
        for mid in range(n):
            for left, right in ((mid, mid), (mid - 1, mid)):
                while left >= 0 and right < n and s[left] == s[right]:
                    cand = cuts[left] + 1
                    if cand < cuts[right + 1]:
                        cuts[right + 1] = cand
                    left -= 1
                    right += 1
        return cuts[n]
```

## C++ 与 Java 的实现细节

分别从奇偶回文中心向外扩展，找到回文区间后用其左端之前的最少切数更新右端。空前缀设为 −1 使整段回文得到零刀。时间 O(n²)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int minCut(string s) {
        int n = s.size();
        vector<int> cuts(n + 1);
        for (int i = 0; i <= n; i++) cuts[i] = i - 1;
        for (int mid = 0; mid < n; mid++)
            for (int parity = 0; parity <= 1; parity++)
                for (int l = mid, r = mid + parity; l >= 0 && r < n && s[l] == s[r]; l--, r++)
                    cuts[r + 1] = min(cuts[r + 1], cuts[l] + 1);
        return cuts[n];
    }
};
```

### Java

```java
class Solution {
    public int minCut(String s) {
        int n = s.length();
        int[] cuts = new int[n + 1];
        for (int i = 0; i <= n; i++) cuts[i] = i - 1;
        for (int mid = 0; mid < n; mid++)
            for (int parity = 0; parity <= 1; parity++)
                for (int l = mid, r = mid + parity;
                    l >= 0 && r < n && s.charAt(l) == s.charAt(r); l--, r++)
                    cuts[r + 1] = Math.min(cuts[r + 1], cuts[l] + 1);
        return cuts[n];
    }
}
```

## 本地复核

Python 3 通过 3 + 85 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

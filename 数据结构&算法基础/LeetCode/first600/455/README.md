# 455. 分发饼干

简单 · 算法 · [原题](https://leetcode.cn/problems/assign-cookies/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../454/README.md) · [下一题](../456/README.md)

一块饼干只分给一个孩子，只有大小达到胃口值才满意，求最多能满足几人。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/assign-cookies/submissions/764050350/) | 25/25 | 14 ms | 92.43% | 21.7 MB | 71.07% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 让最小可用饼干满足最小胃口

将胃口和饼干尺寸升序排列。每次考察最小的未分配饼干，若够满足当前最小胃口就配给他，否则舍去。

### 为什么成立

连最小胃口都无法满足的饼干没有用途。若能够满足，把它分给最小胃口者可以用交换保留其余匹配，并给较大胃口留下更大的饼干。

时间复杂度为 `O(m log m+n log n)`，辅助空间为 `O(m+n)，用于排序`。

### 边界条件

题设孩子数为正，饼干可能为空。满足最后一个孩子后应停止，避免数组越界。

### Python 3

```python
class Solution:
    def findContentChildren(self, g, s):
        g.sort()
        s.sort()
        i = 0
        for size in s:
            if size >= g[i]:
                i += 1
                if i == len(g):
                    break
        return i
```

## C++ 与 Java 的实现细节

胃口和饼干都从小到大排列。优先用恰好够用的最小饼干满足当前孩子，太小的饼干也不可能满足后面的孩子。时间 O(m log m+n log n)，额外空间由原地排序所用栈决定。

### C++

```cpp
class Solution {
public:
    int findContentChildren(vector<int>& g, vector<int>& s) {
        sort(g.begin(), g.end());
        sort(s.begin(), s.end());
        int i = 0;
        for (int x : s)
            if (i < g.size() && x >= g[i]) i++;
        return i;
    }
};
```

### Java

```java
class Solution {
    public int findContentChildren(int[] g, int[] s) {
        Arrays.sort(g);
        Arrays.sort(s);
        int i = 0;
        for (int x : s)
            if (i < g.length && x >= g[i]) i++;
        return i;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

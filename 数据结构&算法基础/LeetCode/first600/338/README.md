# 338. 比特位计数

简单 · 算法 · [原题](https://leetcode.cn/problems/counting-bits/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../337/README.md) · [下一题](../339/README.md)

计算从零到 n 的每个整数含有几个二进制一。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/counting-bits/submissions/764040941/) | 15/15 | 3 ms | 99.17% | 20.1 MB | 25.43% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 去掉最低位的一个一再递推

从一到 n 顺序计算。用 i 与 i−1 做按位与，得到少一个置位的数，读取它已有的计数再加一。

### 为什么成立

减一把最低的一个二进制一变成零，并把其右侧的零变成一。与原数做按位与后，只有原来最低的那个一被清掉。结果严格小于 i，所需答案一定已算好。

时间复杂度为 `O(n)`，辅助空间为 `O(1)，不计输出`。

### 边界条件

从零个一的整数零开始，数组保留第零项。不调用任何内置位计数函数。

### Python 3

```python
class Solution:
    def countBits(self, n):
        bits = [0] * (n + 1)
        for i in range(1, n + 1):
            bits[i] = bits[i & (i - 1)] + 1
        return bits
```

## C++ 与 Java 的实现细节

清除最低置位得到一个更小的数，它的答案已经计算完。直接在输出数组上做递推，时间 O(n)，除输出外只需 O(1) 空间。

### C++

```cpp
class Solution {
public:
    vector<int> countBits(int n) {
        vector<int> a(n + 1);
        for (int i = 1; i <= n; i++)
            a[i] = a[i & (i - 1)] + 1;
        return a;
    }
};
```

### Java

```java
class Solution {
    public int[] countBits(int n) {
        int[] a = new int[n + 1];
        for (int i = 1; i <= n; i++)
            a[i] = a[i & (i - 1)] + 1;
        return a;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

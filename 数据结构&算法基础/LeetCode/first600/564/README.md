# 564. 寻找最近的回文数

困难 · 算法 · [原题](https://leetcode.cn/problems/find-the-closest-palindrome/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../563/README.md) · [下一题](../565/README.md)

找与输入最接近且不等于自身的回文整数，等距时取较小者。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-the-closest-palindrome/submissions/764148021/) | 232/232 | 0 ms | 100.00% | 19 MB | 91.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 镜像相邻前缀并补齐进退位边界

把前半段及其前后相邻值各镜像一次，再加入位数少一位的全九和位数多一位的最小回文。

### 为什么成立

同一位数的回文唯一由前半段决定，且随前缀严格递增。最近的同位数回文只能来自当前或相邻前缀；跨位数时只需考虑最接近的两个边界。

时间复杂度为 `O(d)，按题设至多十八位`，辅助空间为 `O(d)`。

### 边界条件

奇数长度的中位不参与镜像。去掉原数后按距离、数值排序，输入一时能得到零。

### Python 3

```python
class Solution:
    def nearestPalindromic(self, n):
        length = len(n)
        half = (length + 1) // 2
        prefix = int(n[:half])
        value = int(n)
        choices = {10 ** (length - 1) - 1, 10**length + 1}
        for x in (prefix - 1, prefix, prefix + 1):
            left = str(x)
            if len(left) == half:
                choices.add(int(left + left[: length // 2][::-1]))
        choices.discard(value)
        return str(min(choices, key=lambda x: (abs(x - value), x)))
```

## C++ 与 Java 的实现细节

同位数的最近候选来自左半前缀及它的相邻两个整数，额外考虑少一位的全九和多一位的两端为一。忽略原数，距离相同保留较小值。题面至多 18 位，64 位整数可容纳候选。时间 O(位数)，辅助空间 O(位数)。

### C++

```cpp
class Solution {
public:
    string nearestPalindromic(string n) {
        int len = n.size();
        long long x = stoll(n), prefix = stoll(n.substr(0, (len + 1) / 2));
        long long scale = 1;
        for (int i = 0; i < len; i++)
            scale *= 10;
        long long best = scale / 10 - 1;
        for (int delta = -1; delta <= 2; delta++) {
            long long v = prefix + delta;
            if (delta == 2)
                v = scale + 1;
            else {
                long long tail = len % 2 == 1 ? v / 10 : v;
                while (tail > 0) {
                    v = v * 10 + tail % 10;
                    tail /= 10;
                }
            }
            if (v == x) continue;
            long long d = abs(v - x), old = abs(best - x);
            if (d < old || (d == old && v < best)) best = v;
        }
        return to_string(best);
    }
};
```

### Java

```java
class Solution {
    public String nearestPalindromic(String n) {
        int len = n.length();
        long x = Long.parseLong(n), prefix = Long.parseLong(n.substring(0, (len + 1) / 2));
        long scale = 1;
        for (int i = 0; i < len; i++)
            scale *= 10;
        long best = scale / 10 - 1;
        for (int delta = -1; delta <= 2; delta++) {
            long v = prefix + delta;
            if (delta == 2)
                v = scale + 1;
            else {
                long tail = len % 2 == 1 ? v / 10 : v;
                while (tail > 0) {
                    v = v * 10 + tail % 10;
                    tail /= 10;
                }
            }
            if (v == x) continue;
            long d = Math.abs(v - x), old = Math.abs(best - x);
            if (d < old || (d == old && v < best)) best = v;
        }
        return Long.toString(best);
    }
}
```

## 本地复核

Python 3 通过 2 + 66 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

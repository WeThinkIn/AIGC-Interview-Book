# 260. 只出现一次的数字 III

中等 · 算法 · [原题](https://leetcode.cn/problems/single-number-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../259/README.md) · [下一题](../261/README.md)

数组中有两个只出现一次的整数，其他数各出现两次，求这两个整数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/single-number-iii/submissions/764043288/) | 35/35 | 2 ms | 80.99% | 20.6 MB | 60.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用异或结果中的最低置位分组

全体异或得到两个单独值的异或。提取其中最低的一位 1，重新遍历时只异或该位为 1 的组，另一个值由总异或还原。

### 为什么成立

相同值的两次出现进入同一组并相互抵消。目标值在所选位上一定不同，因此每组恰好剩一个单独值。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

题设保证两个值不同，所以分组位存在。Python 的按位运算同样适用于负数。

### Python 3

```python
from operator import xor
from functools import reduce


class Solution:
    def singleNumber(self, nums):
        diff = reduce(xor, nums)
        mask = diff & -diff
        one = 0
        for x in nums:
            if x & mask:
                one ^= x
        return [one, one ^ diff]
```

## C++ 与 Java 的实现细节

全体异或留下两个单独数字的异或。按其中一个置位分组，成对数字仍在同组内抵消。C++ 使用无符号运算求最低位，Java 可直接提取最低置位。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> singleNumber(vector<int>& nums) {
        unsigned bits = 0;
        for (int x : nums)
            bits ^= x;
        unsigned low = bits & -bits;
        int a = 0, b = 0;
        for (int x : nums)
            if (x & low)
                a ^= x;
            else
                b ^= x;
        return {a, b};
    }
};
```

### Java

```java
class Solution {
    public int[] singleNumber(int[] nums) {
        int bits = 0;
        for (int x : nums)
            bits ^= x;
        int low = Integer.lowestOneBit(bits), a = 0, b = 0;
        for (int x : nums)
            if ((x & low) != 0)
                a ^= x;
            else
                b ^= x;
        return new int[] {a, b};
    }
}
```

## 本地复核

Python 3 通过 3 + 101 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

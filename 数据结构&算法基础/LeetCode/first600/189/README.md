# 189. 轮转数组

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../188/README.md) · [下一题](../190/README.md)

把数组原地向右轮转 k 位，允许 k 大于数组长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/rotate-array/submissions/764027491/) | 695/695 | 106 ms | 67.66% | 34.9 MB | 16.53% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 沿下标置换的环搬运元素

将 k 对 n 取模。原位置 i 的元素应移动到 (i+k) mod n。用一个变量携带即将写入的值，同时取走被覆盖的旧值，直到回到起点。

### 为什么成立

返回起点的最小正步数为 n/gcd(n,k)。因此共有 gcd(n,k) 个互不相交的环，用连续的这些起点恰好覆盖全部下标。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

n=6、k=2 时有两个环。只从下标 0 出发会遗漏全部奇数位置。k 是 n 的倍数时无需搬运。

### Python 3

```python
from math import gcd


class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        n = len(nums)
        k %= n
        if not k:
            return
        for start in range(gcd(k, n)):
            i, carry = start, nums[start]
            while True:
                i = (i + k) % n
                nums[i], carry = carry, nums[i]
                if i == start:
                    break
```

## C++ 与 Java 的实现细节

先对长度取模。C++ 调用标准库旋转算法，Java 用三次反转保持两段内部的相对顺序。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        k %= nums.size();
        if (k) std::rotate(nums.begin(), nums.end() - k, nums.end());
    }
};
```

### Java

```java
class Solution {
    private void reverse(int[] a, int i, int j) {
        while (i < j) {
            int t = a[i];
            a[i++] = a[j];
            a[j--] = t;
        }
    }
    public void rotate(int[] nums, int k) {
        k %= nums.length;
        if (k == 0)
            return;
        reverse(nums, 0, nums.length - 1);
        reverse(nums, 0, k - 1);
        reverse(nums, k, nums.length - 1);
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 10 组、Java 通过 2 + 10 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

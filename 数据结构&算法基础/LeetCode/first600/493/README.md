# 493. 翻转对

困难 · 算法 · [原题](https://leetcode.cn/problems/reverse-pairs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../492/README.md) · [下一题](../494/README.md)

求所有满足 i<j 且前一数严格大于后一数两倍的下标对数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/reverse-pairs/submissions/764052208/) | 140/140 | 448 ms | 99.31% | 29.7 MB | 49.83% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用树状数组统计超过两倍阈值的历史值

从左往右遍历，对此前元素按值域排名统计频数。以历史总数减去不大于当前值两倍的数量，得到以本下标结尾的贡献。

### 为什么成立

此前数据正好包含所有符合下标次序的左端点。右侧插入位置覆盖所有小于等于阈值的值，取补集就得到严格大于者。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

先查询再更新。负数也要按数值次序比较，不能假设当前元素不可能满足自身的两倍比较。

### Python 3

```python
from bisect import bisect_right


class Solution:
    def reversePairs(self, nums):
        order = sorted(set(nums))
        rank = {v: i for i, v in enumerate(order, 1)}
        bit = [0] * (len(order) + 1)
        ans = 0
        for i, x in enumerate(nums):
            j = bisect_right(order, 2 * x)
            ans += i
            while j:
                ans -= bit[j]
                j -= j & -j
            j = rank[x]
            while j < len(bit):
                bit[j] += 1
                j += j & -j
        return ans
```

## C++ 与 Java 的实现细节

归并排序在左右半段有序时，针对每个左值移动右指针，统计严格小于其一半的元素。先转 64 位再乘二，避免极值溢出。时间 O(n log n)，辅助空间 O(n)，会重排输入。

### C++

```cpp
class Solution {
    int solve(vector<int>& a, vector<int>& tmp, int l, int r) {
        if (r - l < 2) return 0;
        int mid = (l + r) / 2;
        int count = solve(a, tmp, l, mid) + solve(a, tmp, mid, r);
        for (int i = l, j = mid; i < mid; i++) {
            while (j < r && (long long)a[i] > 2 * (long long)a[j])
                j++;
            count += j - mid;
        }
        int i = l, j = mid;
        for (int p = l; p < r; p++)
            tmp[p] = (j == r || (i < mid && a[i] <= a[j])) ? a[i++] : a[j++];
        copy(tmp.begin() + l, tmp.begin() + r, a.begin() + l);
        return count;
    }

public:
    int reversePairs(vector<int>& nums) {
        vector<int> tmp(nums.size());
        return solve(nums, tmp, 0, nums.size());
    }
};
```

### Java

```java
class Solution {
    private int solve(int[] a, int[] tmp, int l, int r) {
        if (r - l < 2) return 0;
        int mid = (l + r) / 2;
        int count = solve(a, tmp, l, mid) + solve(a, tmp, mid, r);
        for (int i = l, j = mid; i < mid; i++) {
            while (j < r && (long) a[i] > 2 * (long) a[j])
                j++;
            count += j - mid;
        }
        int i = l, j = mid;
        for (int p = l; p < r; p++)
            tmp[p] = (j == r || (i < mid && a[i] <= a[j])) ? a[i++] : a[j++];
        System.arraycopy(tmp, l, a, l, r - l);
        return count;
    }
    public int reversePairs(int[] nums) {
        return solve(nums, new int[nums.length], 0, nums.length);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

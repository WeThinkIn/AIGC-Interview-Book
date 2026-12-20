# 540. 有序数组中的单一元素

中等 · 算法 · [原题](https://leetcode.cn/problems/single-element-in-a-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../539/README.md) · [下一题](../541/README.md)

在其余元素都连续出现两次的有序数组中找到只出现一次的元素。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/single-element-in-a-sorted-array/submissions/764054314/) | 18/18 | 0 ms | 100.00% | 26.5 MB | 67.92% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用异或一定位原配对下标

将零和一、二和三依次视为自然配对。中点与中点异或一的位置相等，说明单独出现的数还在右侧。

### 为什么成立

单一元素出现以前，所有自然配对均相等。单一元素占去一个位置后，后面的相同元素跨越自然配对边界，原配对都不相等。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

循环内中点严格小于最后下标，因此异或一得到的下标也合法。只剩一个数时直接返回。

### Python 3

```python
class Solution:
    def singleNonDuplicate(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] == nums[mid ^ 1]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

## C++ 与 Java 的实现细节

孤立数之前的每对数字都从偶数下标开始，之后的配对起点变为奇数。把中点调整到偶数位，再根据相邻值是否相等排除一半区间。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int singleNonDuplicate(vector<int>& nums) {
        int l = 0, r = nums.size() - 1;
        while (l < r) {
            int mid = ((l + r) / 2) & ~1;
            if (nums[mid] == nums[mid + 1])
                l = mid + 2;
            else
                r = mid;
        }
        return nums[l];
    }
};
```

### Java

```java
class Solution {
    public int singleNonDuplicate(int[] nums) {
        int l = 0, r = nums.length - 1;
        while (l < r) {
            int mid = ((l + r) / 2) & ~1;
            if (nums[mid] == nums[mid + 1])
                l = mid + 2;
            else
                r = mid;
        }
        return nums[l];
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

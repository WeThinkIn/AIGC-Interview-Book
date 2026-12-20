# 153. 寻找旋转排序数组中的最小值

中等 · 算法 · [原题](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../152/README.md) · [下一题](../154/README.md)

互异升序数组经过旋转，找出最小元素。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-minimum-in-rotated-sorted-array/submissions/764029784/) | 150/150 | 0 ms | 100.00% | 19.2 MB | 38.18% |
| [C++](solution.cpp) | 回执待核对 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较中点和右端来保留最小值

维护闭区间。中点比右端大时，下降断点一定在中点右侧，左端移到 mid+1。否则右半段有序，令右端收缩到 mid。

### 为什么成立

若右半段跨过断点，最小值只能出现在断点右侧。若没有跨过，右端到中点之间的值都不小于中点。两种更新都保留了至少一个最小值。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

第二种更新不能写成 mid−1，中点本身可能就是最小值。没有发生有效旋转时最终会收敛到下标零。

### Python 3

```python
class Solution:
    def findMin(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] > nums[hi]:
                lo = mid + 1
            else:
                hi = mid
        return nums[lo]
```

## C++ 与 Java 的实现细节

中点比右端大说明旋转断点在右半区，否则最小值可能就是中点，需要保留。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findMin(vector<int>& nums) {
        int l = 0, r = nums.size() - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] > nums[r])
                l = mid + 1;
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
    public int findMin(int[] nums) {
        int l = 0, r = nums.length - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] > nums[r])
                l = mid + 1;
            else
                r = mid;
        }
        return nums[l];
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

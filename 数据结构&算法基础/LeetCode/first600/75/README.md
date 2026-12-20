# 75. 颜色分类

中等 · 算法 · [原题](https://leetcode.cn/problems/sort-colors/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../74/README.md) · [下一题](../76/README.md)

把只含 0、1、2 的数组原地排成三段。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764031235/) | 90/90 | 0 ms | 100.00% | 18.9 MB | 98.62% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764170472/) | 90/90 | 0 ms | 100.00% | 11.4 MB | 77.40% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/sort-colors/submissions/764170524/) | 90/90 | 0 ms | 100.00% | 42.8 MB | 70.52% |

</div>

## 用三个指针维护已分区与未知区

维护左边界 lo、扫描位置 i 和右边界 hi。遇到 0 把它送往左边界，遇到 1 直接跳过，遇到 2 则与未知区最右端交换并收缩右边界。

### 为什么成立

每次循环开始时，lo 左侧全为 0，lo 到 i 之前全为 1，hi 右侧全为 2。每步都能让未知区缩小一个元素，结束时三个区域自然有序。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

从右侧换回的值还没检查，遇到 2 后不能立刻递增 i。输入 [1,2,0] 可以暴露这个错误。

### Python 3

```python
class Solution:
    def sortColors(self, nums):
        lo = i = 0
        hi = len(nums) - 1
        while i <= hi:
            if nums[i] == 2:
                nums[i], nums[hi] = nums[hi], nums[i]
                hi -= 1
            else:
                if nums[i] == 0:
                    nums[lo], nums[i] = nums[i], nums[lo]
                    lo += 1
                i += 1
```

## C++ 与 Java 的实现细节

左侧固定零，右侧固定二，中间保留待分类区。与右端交换后当前位置仍未知，不能立即前进。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void sortColors(vector<int>& nums) {
        int left = 0, i = 0, right = nums.size() - 1;
        while (i <= right) {
            if (nums[i] == 0) {
                nums[i++] = nums[left];
                nums[left++] = 0;
            } else if (nums[i] == 2) {
                nums[i] = nums[right];
                nums[right--] = 2;
            } else
                i++;
        }
    }
};
```

### Java

```java
class Solution {
    public void sortColors(int[] nums) {
        int left = 0, i = 0, right = nums.length - 1;
        while (i <= right) {
            if (nums[i] == 0) {
                nums[i++] = nums[left];
                nums[left++] = 0;
            } else if (nums[i] == 2) {
                nums[i] = nums[right];
                nums[right--] = 2;
            } else
                i++;
        }
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

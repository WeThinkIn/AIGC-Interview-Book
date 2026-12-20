# 217. 存在重复元素

简单 · 算法 · [原题](https://leetcode.cn/problems/contains-duplicate/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../216/README.md) · [下一题](../218/README.md)

判断数组内是否有至少出现两次的值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/contains-duplicate/submissions/764042456/) | 80/80 | 10 ms | 93.85% | 32.5 MB | 41.95% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用集合大小判断是否重复

将数组转换为集合，比较去重前后的元素数量。

### 为什么成立

每个不同值在集合里恰保留一份。数量减少等价于至少一个值的出现次数大于一。

时间复杂度为 `平均 O(n)`，辅助空间为 `O(n)`。

### 边界条件

负数和零与其他整数处理方式相同。若输入可改写且内存有限，也可先排序再检查相邻值。

### Python 3

```python
class Solution:
    def containsDuplicate(self, nums):
        return len(set(nums)) != len(nums)
```

## C++ 与 Java 的实现细节

把查重与插入合成一次哈希表操作，第一次插入失败就返回。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    bool containsDuplicate(vector<int>& nums) {
        unordered_set<int> seen;
        seen.reserve(nums.size());
        for (int x : nums)
            if (!seen.insert(x).second) return true;
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean containsDuplicate(int[] nums) {
        Set<Integer> seen = new HashSet<>();
        for (int x : nums)
            if (!seen.add(x)) return true;
        return false;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)

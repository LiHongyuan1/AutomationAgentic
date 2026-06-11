# language: zh-CN
Feature: 导航搜索功能
  作为驾驶员
  我想要在车机上搜索目的地
  以便快速获取导航路线

  Background:
    Given 车机已开机并处于主屏幕
    And GPS信号正常

  @smoke @P0
  Scenario: 搜索热门目的地
    When 点击导航图标
    And 等待地图页面加载
    Then 应该显示地图界面和搜索框
    When 点击搜索框
    And 输入"天安门"
    And 点击搜索按钮
    Then 应该显示包含天安门的搜索结果

  @P1
  Scenario: 搜索不存在的地址
    When 点击导航图标
    And 点击搜索框
    And 输入"不存在的地址xyz123"
    And 点击搜索按钮
    Then 应该显示"未找到结果"或类似的提示

  @P1
  Scenario Outline: 搜索不同类型的目的地
    When 点击导航图标
    And 点击搜索框
    And 输入"<目的地>"
    And 点击搜索按钮
    Then 应该显示与"<目的地>"相关的搜索结果

    Examples:
      | 目的地     |
      | 首都机场   |
      | 北京西站   |
      | 颐和园     |

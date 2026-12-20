# SPDX-License-Identifier: Apache-2.0

"""Orange & obsidian dark/light design tokens and QSS stylesheet builder."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ThemePalette:
    name: str
    bg_root: str
    bg_surface: str
    bg_elevated: str
    bg_sidebar: str
    border: str
    text_primary: str
    text_secondary: str
    text_muted: str
    accent: str
    accent_hover: str
    accent_soft: str
    success: str
    warning: str
    danger: str
    info: str


DARK_PALETTE = ThemePalette(
    name="dark",
    bg_root="#0C0D10",
    bg_surface="#14161B",
    bg_elevated="#1C1F26",
    bg_sidebar="#101216",
    border="#262A34",
    text_primary="#F2F4F8",
    text_secondary="#B4BBC8",
    text_muted="#737B8C",
    accent="#FF6B1A",
    accent_hover="#FF853D",
    accent_soft="#2A1B13",
    success="#2ECC71",
    warning="#F5A623",
    danger="#EF4444",
    info="#38BDF8",
)

LIGHT_PALETTE = ThemePalette(
    name="light",
    bg_root="#F4F5F7",
    bg_surface="#FFFFFF",
    bg_elevated="#EBEEF2",
    bg_sidebar="#EAECEF",
    border="#D2D7E0",
    text_primary="#14171F",
    text_secondary="#454D5C",
    text_muted="#6E7787",
    accent="#E85A0C",
    accent_hover="#FF6B1A",
    accent_soft="#FFE8D9",
    success="#16A34A",
    warning="#D97706",
    danger="#DC2626",
    info="#0284C7",
)


def get_palette(theme_name: str) -> ThemePalette:
    return LIGHT_PALETTE if theme_name == "light" else DARK_PALETTE


def build_stylesheet(theme_name: str = "dark") -> str:
    p = get_palette(theme_name)
    return f"""
QWidget {{
    background-color: {p.bg_root};
    color: {p.text_primary};
    font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
    font-size: 13px;
}}

QMainWindow, QDialog {{
    background-color: {p.bg_root};
}}

#Sidebar {{
    background-color: {p.bg_sidebar};
    border-right: 1px solid {p.border};
}}

#BrandTitle {{
    color: {p.accent};
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.5px;
    background: transparent;
}}

#BrandSubtitle {{
    color: {p.text_muted};
    font-size: 11px;
    background: transparent;
}}

QPushButton#NavButton {{
    background-color: transparent;
    color: {p.text_secondary};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 4px;
    padding: 8px 12px;
    text-align: left;
    font-weight: 500;
}}

QPushButton#NavButton:hover {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
}}

QPushButton#NavButton:checked {{
    background-color: {p.accent_soft};
    color: {p.accent};
    border-left: 3px solid {p.accent};
    font-weight: 600;
}}

QFrame#Card {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border};
    border-radius: 8px;
}}

QLabel#PageTitle {{
    font-size: 22px;
    font-weight: 700;
    color: {p.text_primary};
    background: transparent;
}}

QLabel#SectionTitle {{
    font-size: 14px;
    font-weight: 600;
    color: {p.text_primary};
    background: transparent;
}}

QLabel#MutedLabel {{
    color: {p.text_muted};
    background: transparent;
}}

QLabel#MetricValue {{
    font-size: 20px;
    font-weight: 700;
    color: {p.accent};
    background: transparent;
}}

QLabel#StatusPill {{
    background-color: {p.bg_elevated};
    color: {p.text_secondary};
    border: 1px solid {p.border};
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 11px;
}}

QPushButton {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 6px 14px;
    font-weight: 500;
}}

QPushButton:hover {{
    border-color: {p.accent};
    color: {p.accent};
}}

QPushButton#PrimaryButton {{
    background-color: {p.accent};
    color: #FFFFFF;
    border: 1px solid {p.accent};
    font-weight: 600;
}}

QPushButton#PrimaryButton:hover {{
    background-color: {p.accent_hover};
    border-color: {p.accent_hover};
    color: #FFFFFF;
}}

QPushButton:disabled {{
    color: {p.text_muted};
    border-color: {p.border};
    background-color: {p.bg_surface};
}}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background-color: {p.bg_surface};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 6px 10px;
}}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{
    border-color: {p.accent};
}}

QTabWidget::pane {{
    border: 1px solid {p.border};
    border-radius: 6px;
    background-color: {p.bg_root};
    padding: 4px;
}}

QTabBar::tab {{
    background-color: {p.bg_surface};
    color: {p.text_secondary};
    border: 1px solid {p.border};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 14px;
    margin-right: 2px;
}}

QTabBar::tab:selected {{
    background-color: {p.bg_elevated};
    color: {p.accent};
    border-color: {p.accent};
    font-weight: 600;
}}

QToolBox::tab {{
    background-color: {p.bg_surface};
    color: {p.text_secondary};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 6px 10px;
    font-weight: 600;
}}

QToolBox::tab:selected {{
    background-color: {p.accent_soft};
    color: {p.accent};
    border-color: {p.accent};
}}

QGroupBox {{
    border: 1px solid {p.border};
    border-radius: 8px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    color: {p.text_secondary};
}}

QCheckBox {{
    spacing: 8px;
    color: {p.text_primary};
}}

QSplitter::handle {{
    background-color: {p.border};
}}

QListWidget, QTableWidget {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border};
    border-radius: 6px;
    gridline-color: {p.border};
    alternate-background-color: {p.bg_elevated};
}}

QHeaderView::section {{
    background-color: {p.bg_elevated};
    color: {p.text_secondary};
    border: none;
    border-bottom: 1px solid {p.border};
    padding: 6px 8px;
    font-weight: 600;
}}

QProgressBar {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 4px;
    height: 10px;
    text-align: center;
    font-size: 10px;
}}

QProgressBar::chunk {{
    background-color: {p.accent};
    border-radius: 3px;
}}

QStatusBar {{
    background-color: {p.bg_sidebar};
    border-top: 1px solid {p.border};
    color: {p.text_secondary};
    font-size: 11px;
}}

QScrollArea {{
    border: none;
    background: transparent;
}}
"""
